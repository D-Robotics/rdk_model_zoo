"""Tests for the sample-contract checker.

Positive and negative fixtures live in ``fixtures/``; every negative
fixture was constructed first and pins a rule ID plus a path:line, so the
checker cannot pass merely by running on well-formed input.

Run with:
  python3 -m unittest discover -s utils/tools/sample_contract/tests -v
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
FIXTURES = TESTS_DIR / "fixtures"


def load_check():
    """Import check.py with proper sys.modules registration."""

    module_name = "sample_contract_check"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        module_name, TESTS_DIR.parent / "check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


CHECK = load_check()


def run_link_check(content: str, anchor_ids: frozenset[str] = frozenset()):
    """Write one temporary README and run the real check_links on it.

    Returns the findings; temp documents keep the regression fixtures for
    the fenced-code rule out of the committed fixture tree.
    """

    report = CHECK.SampleReport(path="(temporary readme)")
    with tempfile.TemporaryDirectory() as tmp:
        readme = Path(tmp) / "README.md"
        readme.write_text(content, encoding="utf-8")
        CHECK.check_links(report, readme, set(anchor_ids))
    return report.findings


def run_fixture(name: str, *extra: str):
    """Run check.main against one fixture; return (exit code, stdout)."""

    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = CHECK.main(["--sample", str(FIXTURES / name), *extra])
    return code, stdout.getvalue()


def report_for(name: str, rule_set: str = "strict"):
    """Run run_sample directly; return the SampleReport."""

    templates = CHECK.load_template_anchors(
        CHECK.REPO_ROOT / "docs/sample-standards/templates")
    return CHECK.run_sample(FIXTURES / name, templates, "import",
                            rule_set=rule_set)


def findings_for(report, rule: str):
    return [f for f in report.findings if f.rule == rule]


class GoodSampleTests(unittest.TestCase):
    def test_compliant_fixture_passes_with_exit_zero(self):
        code, output = run_fixture("good_sample")
        self.assertEqual(code, 0)
        self.assertIn("0 violations", output)

    def test_cli_defaults_actually_verified_in_import_mode(self):
        report = report_for("good_sample")
        cli_skips = [s for s in report.skips if s.rule == CHECK.RULE_CLI]
        self.assertEqual(cli_skips, [])
        self.assertEqual(findings_for(report, CHECK.RULE_CLI), [])

    def test_stage_purity_reports_policy_skip_visibly(self):
        report = report_for("good_sample")
        skips = [s for s in report.skips if s.rule == CHECK.RULE_PURITY]
        self.assertTrue(
            any(s.path.endswith("main.py") and "CLI layer" in s.reason
                for s in skips))
        self.assertEqual(findings_for(report, CHECK.RULE_PURITY), [])


class MissingSectionTests(unittest.TestCase):
    def test_missing_duplicate_and_order_findings_with_lines(self):
        report = report_for("bad_sections")
        findings = findings_for(report, CHECK.RULE_SECTIONS)
        messages = [f.message for f in findings]
        self.assertTrue(
            any("missing required section anchor 'quickstart'" in m
                and f.path.endswith("README.md")
                for f, m in zip(findings, messages)))
        duplicate = [f for f in findings if "duplicate anchor id" in f.message]
        self.assertEqual(len(duplicate), 1)
        self.assertIn("'overview'", duplicate[0].message)
        self.assertEqual(duplicate[0].line, 11)
        self.assertTrue(
            any("order deviates from template" in m and "support-matrix" in m
                for m in messages))

    def test_chinese_readme_stays_clean(self):
        report = report_for("bad_sections")
        self.assertEqual(
            [f for f in findings_for(report, CHECK.RULE_SECTIONS)
             if f.path.endswith("README_cn.md")], [])


class BrokenLinkTests(unittest.TestCase):
    def test_local_and_fragment_links_fail_with_lines(self):
        report = report_for("bad_links")
        findings = findings_for(report, CHECK.RULE_LINKS)
        self.assertEqual(len(findings), 3)
        by_line = {f.line: f.message for f in findings}
        self.assertIn("model/README.md", by_line[36])
        self.assertIn("test_data/missing.png", by_line[37])
        self.assertIn("#no-such-anchor", by_line[39])

    def test_external_links_are_out_of_scope(self):
        _, output = run_fixture("bad_links")
        self.assertNotIn("example.com", output)


class FencedCodeLinkTests(unittest.TestCase):
    # Rendered Markdown shows fenced code verbatim: a link-shaped snippet
    # such as YOLOv5's ``[i](x[i])`` indexing inside a fence is source
    # text, not a hyperlink.  check_links must therefore scan only the
    # prose outside fences — while real broken links before/after a fence
    # keep failing at their exact original line numbers.

    def test_yolov5_indexing_inside_python_fence_is_not_a_link(self):
        # Reproduces samples/vision/yolov5/conversion/README.md:46 (and
        # README_cn.md): 2 false "x[i]" findings from the fenced snippet.
        content = (
            "# temporary fenced README\n"
            "\n"
            "<a id=\"overview\"></a>\n"
            "\n"
            "Valid [fragment](#overview) link.\n"
            "\n"
            "```python\n"
            "def forward(self, x):\n"
            "    return [self.m[i](x[i]).permute(0, 2, 3, 1).contiguous()"
            " for i in range(self.nl)]\n"
            "```\n"
        )
        self.assertEqual(
            [f.message for f in run_link_check(content, {"overview"})], [])

    def test_broken_links_before_and_after_fence_fail_with_exact_lines(self):
        content = (
            "# temporary fenced README\n"                       # 1
            "\n"                                                # 2
            "<a id=\"overview\"></a>\n"                         # 3
            "\n"                                                # 4
            "Broken [model guide](model/README.md) before.\n"   # 5
            "\n"                                                # 6
            "```python\n"                                       # 7
            "def forward(self, x):\n"                           # 8
            "    return [self.m[i](x[i]).permute(0, 2, 3, 1)"
            ".contiguous() for i in range(self.nl)]\n"          # 9
            "```\n"                                             # 10
            "\n"                                                # 11
            "Broken ![photo](test_data/missing.png) and the\n"  # 12
            "[broken fragment](#no-such-anchor) after.\n"       # 13
        )
        findings = run_link_check(content, {"overview"})
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [5, 12, 13])
        self.assertIn("model/README.md", by_line[5])
        self.assertIn("test_data/missing.png", by_line[12])
        self.assertIn("#no-such-anchor", by_line[13])

    def test_tilde_fence_ignores_content_and_backticks_do_not_close_it(self):
        content = (
            "# temporary tilde README\n"                                  # 1
            "\n"                                                          # 2
            "Broken [guide](no/such.md) before the tilde fence.\n"        # 3
            "\n"                                                          # 4
            "~~~bash [i](tilde.md)\n"                                     # 5
            "run [fenced](fenced.md) with ```bash markers\n"              # 6
            "```bash\n"                                                   # 7
            "wget [x](y.md)\n"                                            # 8
            "~~~\n"                                                       # 9
            "\n"                                                          # 10
            "Broken [after](also-missing.md) after the tilde fence.\n"    # 11
        )
        findings = run_link_check(content)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [3, 11])
        self.assertIn("no/such.md", by_line[3])
        self.assertIn("also-missing.md", by_line[11])

    def test_shorter_backtick_fence_does_not_close_longer_fence(self):
        content = (
            "# temporary longer-fence README\n"                   # 1
            "\n"                                                  # 2
            "````markdown\n"                                      # 3
            "```python\n"                                         # 4
            "[inner](not-a-link.md)\n"                            # 5
            "```\n"                                               # 6
            "still fenced [content](fenced-too.md)\n"             # 7
            "````\n"                                              # 8
            "\n"                                                  # 9
            "Broken [after](missing.md) outside.\n"               # 10
        )
        findings = run_link_check(content)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [10])
        self.assertIn("missing.md", by_line[10])

    def test_closing_fence_with_info_string_does_not_close(self):
        content = (
            "# temporary info-closer README\n"                     # 1
            "\n"                                                   # 2
            "```text\n"                                            # 3
            "```python [hidden](not-a-link.md)\n"                  # 4
            "```\n"                                                # 5
            "\n"                                                   # 6
            "Broken [after](missing.md) outside.\n"                # 7
        )
        findings = run_link_check(content)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [7])
        self.assertIn("missing.md", by_line[7])

    def test_fence_indented_up_to_three_spaces_is_a_fence(self):
        content = (
            "# temporary indented README\n"             # 1
            "\n"                                        # 2
            "   ```python\n"                            # 3
            "   [i](x[i]) code line\n"                  # 4
            "   ```\n"                                  # 5
            "\n"                                        # 6
            "Broken [after](missing.md) outside.\n"     # 7
        )
        findings = run_link_check(content)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [7])
        self.assertIn("missing.md", by_line[7])

    def test_unterminated_fence_masks_to_end_of_document(self):
        content = (
            "# temporary unterminated README\n"              # 1
            "\n"                                             # 2
            "Broken [before](gone.md) before the fence.\n"   # 3
            "\n"                                             # 4
            "```python\n"                                    # 5
            "[never closed](fenced.md) trailing content\n"   # 6
        )
        findings = run_link_check(content)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [3])
        self.assertIn("gone.md", by_line[3])


class CliDriftTests(unittest.TestCase):
    def test_drift_missing_and_extra_options_reported_per_language(self):
        report = report_for("bad_cli_drift")
        findings = findings_for(report, CHECK.RULE_CLI)
        joined = " | ".join(f.message for f in findings)
        self.assertIn("[en] default drift for --top-k: parser '5' "
                      "vs README '3'", joined)
        self.assertIn("parser option --threshold (default 'null') "
                      "is not documented", joined)
        self.assertIn("documents option --extra-opt absent from the parser",
                      joined)
        self.assertNotIn("[zh]", joined)

    def test_drift_lines_point_at_table_rows(self):
        report = report_for("bad_cli_drift")
        findings = findings_for(report, CHECK.RULE_CLI)
        self.assertTrue(all(f.line >= 20 for f in findings))

    def test_static_mode_skips_cli_without_claiming_pass(self):
        code, output = run_fixture("bad_cli_drift", "--parser-mode", "static")
        self.assertEqual(code, 1)
        self.assertIn("static parser mode: build_parser not executed "
                      "(no pass implied)", output)
        self.assertNotIn("[en] default drift", output)


class ShortOptionAliasTests(unittest.TestCase):
    # A README may document a single-dash short alias (``-i``) as its own
    # table row while the parser registers it on the long flag — the
    # Faster R-CNN ``-i``/``--input`` layout.  The extraction must read the
    # short row without inventing options from negative numbers, hyphenated
    # prose, or the interior of ``--long`` flags.

    def test_short_alias_row_and_parser_alias_verify_clean(self):
        report = report_for("good_sample")
        self.assertEqual(findings_for(report, CHECK.RULE_CLI), [])

        readme = FIXTURES / "good_sample" / "runtime" / "python" / "README.md"
        options, _, _ = CHECK.extract_parameter_table(readme)
        self.assertEqual(options["--input"], "input.jpg")
        self.assertEqual(options["-i"], "input.jpg")

        main_py = FIXTURES / "good_sample" / "runtime" / "python" / "main.py"
        parser = CHECK.import_build_parser(main_py)
        self.assertEqual(
            CHECK.collect_parser_defaults(parser)["-i"], "input.jpg")

    def test_option_extraction_boundaries(self):
        findall = CHECK.OPTION_RE.findall
        self.assertEqual(findall("`-i`"), ["-i"])
        self.assertEqual(findall("-i, --input"), ["-i", "--input"])
        self.assertEqual(findall("`--input`"), ["--input"])
        self.assertEqual(findall("`--reset-every`"), ["--reset-every"])
        # Negative numbers, hyphenated prose and a lone dash are not options.
        self.assertEqual(findall("-1"), [])
        self.assertEqual(findall("end-to-end"), [])
        self.assertEqual(findall("-"), [])


class StagePurityTests(unittest.TestCase):
    def test_download_save_subprocess_calls_flagged_with_lines(self):
        report = report_for("bad_stage_purity")
        findings = findings_for(report, CHECK.RULE_PURITY)
        by_line = {f.line: f.message for f in findings}
        self.assertEqual(sorted(by_line), [16, 21, 24, 28])
        self.assertIn("pre_process() calls open()", by_line[16])
        self.assertIn("file write/save", by_line[16])
        self.assertIn("forward() calls urllib.request.urlretrieve()",
                      by_line[21])
        self.assertIn("download/network", by_line[21])
        self.assertIn("forward() calls cv2.imwrite()", by_line[24])
        self.assertIn("post_process() calls subprocess.run()", by_line[28])
        self.assertIn("subprocess", by_line[28])

    def test_non_stage_helpers_are_not_flagged(self):
        report = report_for("bad_stage_purity")
        joined = " ".join(f.message for f in report.findings)
        self.assertNotIn("save_report", joined)


class CanonicalStagePurityTests(unittest.TestCase):
    # 2026-10-05 readable-runtime rollout: preprocess/infer/postprocess are
    # the primary stage spellings and cli.py module-level helpers are the
    # application boundary.

    def test_canonical_stage_download_and_save_are_flagged(self):
        report = report_for("bad_stage_purity_canonical")
        findings = findings_for(report, CHECK.RULE_PURITY)
        messages = " | ".join(f.message for f in findings)
        self.assertIn("preprocess() calls urllib.request.urlretrieve()",
                      messages)
        self.assertIn("download/network", messages)
        self.assertIn("infer() calls cv2.imwrite()", messages)
        self.assertIn("postprocess() calls np.save()", messages)
        self.assertIn("infer_calibration() calls open()", messages)
        self.assertIn("file write/save", messages)

    def test_canonical_findings_pin_their_lines(self):
        report = report_for("bad_stage_purity_canonical")
        by_call = {}
        for finding in findings_for(report, CHECK.RULE_PURITY):
            if finding.path.endswith("task.py"):
                stage = finding.message.split(" calls ")[0]
                by_call[stage.removeprefix("stage function ")] = finding.line
        self.assertEqual(
            by_call,
            {"preprocess()": 21, "infer()": 25, "postprocess()": 29,
             "infer_calibration()": 36})

    def test_cli_module_level_helpers_are_boundary_skips_not_findings(self):
        report = report_for("bad_stage_purity_canonical")
        purity = findings_for(report, CHECK.RULE_PURITY)
        self.assertFalse(any("run_prepare" in f.message for f in purity))
        skips = [s for s in report.skips
                 if s.rule == CHECK.RULE_PURITY and s.path.endswith("cli.py")]
        self.assertEqual(len(skips), 1)
        self.assertIn("run_prepare", skips[0].reason)
        self.assertIn("CLI", skips[0].reason)

    def test_stage_methods_inside_cli_files_stay_checked(self):
        report = report_for("bad_stage_purity_canonical")
        matched = [f for f in findings_for(report, CHECK.RULE_PURITY)
                   if "postprocess() calls cv2.imwrite()" in f.message]
        self.assertEqual(len(matched), 1)
        self.assertTrue(matched[0].path.endswith("cli.py"))

    def test_non_stage_helper_in_canonical_fixture_stays_clean(self):
        report = report_for("bad_stage_purity_canonical")
        joined = " ".join(f.message for f in report.findings)
        self.assertNotIn("save_report", joined)


class I18nParamsTests(unittest.TestCase):
    def test_option_set_and_default_mismatch_between_languages(self):
        report = report_for("bad_i18n_params")
        findings = findings_for(report, CHECK.RULE_I18N)
        joined = " | ".join(f.message for f in findings)
        self.assertIn("option --top-k documented only in the English table",
                      joined)
        self.assertIn("option --topk documented only in the Chinese table",
                      joined)
        self.assertIn("default mismatch for --target: en 'auto' vs zh 'x5'",
                      joined)
        self.assertEqual(len(findings), 3)

    def test_missing_main_py_is_a_skip_not_a_pass(self):
        report = report_for("bad_i18n_params")
        skips = [s for s in report.skips if s.rule == CHECK.RULE_CLI]
        self.assertEqual(len(skips), 2)
        self.assertTrue(all("no runtime/python/main.py" in s.reason
                            for s in skips))


class ImportFailureTests(unittest.TestCase):
    def test_parser_import_failure_is_recorded_as_skip(self):
        report = report_for("bad_import_runtime")
        skips = [s for s in report.skips if s.rule == CHECK.RULE_CLI]
        self.assertEqual(len(skips), 2)
        self.assertTrue(all("parser import failed (RuntimeError: boom"
                            in s.reason for s in skips))
        self.assertEqual(findings_for(report, CHECK.RULE_CLI), [])


class PairingTests(unittest.TestCase):
    def test_missing_chinese_readme_reported_at_model_level(self):
        report = report_for("bad_pair")
        pair = findings_for(report, CHECK.RULE_PAIR)
        self.assertEqual(len(pair), 1)
        self.assertTrue(pair[0].path.endswith("bad_pair/model"))
        self.assertIn("README_cn.md missing", pair[0].message)


class ScopeTests(unittest.TestCase):
    def test_maintained_scope_resolves_the_committed_list(self):
        list_path = CHECK.REPO_ROOT / "utils/tools/sample_contract/sample-scope.md"
        paths, findings = CHECK.resolve_maintained_scope(
            list_path, CHECK.REPO_ROOT / "samples")
        names = {path.name for path in paths}
        self.assertIn("resnet", names)
        self.assertIn("paddle_ocr", names)
        self.assertIn("ultralytics_yolo", names)
        self.assertEqual(findings, [])

    def test_unresolvable_rows_fail_scope_resolution(self):
        # A row whose directory does not exist must fail resolution so typos
        # cannot silently drop a sample out of the checked scope; resolvable
        # rows in the same list are still returned.
        list_text = (
            "# Maintained samples\n\n"
            "| Domain | Sample |\n"
            "| --- | --- |\n"
            "| vision | resnet |\n"
            "| vision | boguswidget |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            list_path = Path(tmp) / "scope.md"
            list_path.write_text(list_text, encoding="utf-8")
            paths, findings = CHECK.resolve_maintained_scope(
                list_path, CHECK.REPO_ROOT / "samples")
        self.assertEqual([path.name for path in paths], ["resnet"])
        self.assertEqual(len(findings), 1)
        self.assertIn("boguswidget", findings[0].message)

    def test_deprecated_migration_scope_alias_is_rejected(self):
        # The unified migration is complete: only --scope maintained is
        # accepted and the hidden --migration-map alias is gone.
        self.assertEqual(CHECK.main(["--scope", "migration"]), 2)
        with self.assertRaises(SystemExit):
            CHECK.build_arg_parser().parse_args(
                ["--migration-map", "scope.md"])


class RuleSetTests(unittest.TestCase):
    """The delivery rule set narrows CI to the delivery-decidable rules."""

    def test_strict_is_the_default(self):
        args = CHECK.build_arg_parser().parse_args([])
        self.assertEqual(args.rule_set, "strict")

    def test_delivery_drops_order_but_keeps_presence_and_uniqueness(self):
        report = report_for("bad_sections", rule_set="delivery")
        messages = [f.message
                    for f in findings_for(report, CHECK.RULE_SECTIONS)]
        self.assertFalse(
            any("order deviates from template" in m for m in messages))
        self.assertTrue(
            any("missing required section anchor 'quickstart'" in m
                for m in messages))
        self.assertEqual(
            len([m for m in messages if "duplicate anchor id" in m]), 1)

    def test_delivery_skips_stage_purity_with_a_recorded_skip(self):
        report = report_for("bad_stage_purity_canonical", rule_set="delivery")
        self.assertEqual(findings_for(report, CHECK.RULE_PURITY), [])
        skips = [s for s in report.skips if s.rule == CHECK.RULE_PURITY]
        self.assertEqual(len(skips), 1)
        self.assertIn("delivery rule set", skips[0].reason)
        self.assertIn("strict", skips[0].reason)

    def test_delivery_keeps_pairing_links_and_cli_defaults(self):
        for fixture, rule in (("bad_pair", CHECK.RULE_PAIR),
                              ("bad_links", CHECK.RULE_LINKS),
                              ("bad_cli_drift", CHECK.RULE_CLI)):
            with self.subTest(fixture=fixture):
                report = report_for(fixture, rule_set="delivery")
                self.assertTrue(findings_for(report, rule))

    def test_report_records_the_selected_rule_set(self):
        code, stdout = run_fixture("good_sample", "--format", "json",
                                   "--rule-set", "delivery")
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["rule_set"], "delivery")
        self.assertTrue(any(s["rule"] == CHECK.RULE_PURITY
                            for s in payload["samples"][0]["skips"]))


class ExemptionTests(unittest.TestCase):
    def test_matching_exemption_suppresses_one_finding(self):
        target = CHECK.display_path(FIXTURES / "bad_links/README.md")
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": CHECK.RULE_LINKS, "path": target, "line": 36,
                "reason": "fixture link intentionally absent (test)",
            }]}), encoding="utf-8")
            code, output = run_fixture("bad_links", "--exemptions",
                                       str(exempt))
        self.assertEqual(code, 1)  # two real findings remain
        self.assertIn("1 exemptions applied", output)
        self.assertIn("fixture link intentionally absent", output)

    def test_unused_exemption_is_itself_a_violation(self):
        target = CHECK.display_path(FIXTURES / "bad_links/README.md")
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": CHECK.RULE_LINKS, "path": target, "line": 999,
                "reason": "stale entry that matches nothing",
            }]}), encoding="utf-8")
            code, output = run_fixture("bad_links", "--exemptions",
                                       str(exempt))
        self.assertEqual(code, 1)
        self.assertIn(CHECK.RULE_EXEMPTION, output)
        self.assertIn("unused exemption", output)

    def test_exemptions_without_reason_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": CHECK.RULE_LINKS, "path": "x", "line": 1,
            }]}), encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), \
                    contextlib.redirect_stderr(stderr):
                code = CHECK.main(["--sample", str(FIXTURES / "bad_links"),
                                   "--exemptions", str(exempt)])
        self.assertEqual(code, 2)
        self.assertIn("malformed exemption", stderr.getvalue())

    def test_message_pinned_exemption_tolerates_only_that_finding(self):
        # B1-R6 baseline semantics: R-README-SECTIONS reports every
        # missing anchor at line 0, so the baseline entries pin the exact
        # message.  A pinned entry suppresses its finding and nothing
        # else at the same rule/path/line.
        report = report_for("bad_sections")
        pinned = next(f for f in report.findings
                      if f.rule == CHECK.RULE_SECTIONS)
        target = CHECK.display_path(Path(pinned.path))
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": pinned.rule, "path": target, "line": pinned.line,
                "message": pinned.message,
                "reason": "one pinned baseline entry (test)",
            }]}), encoding="utf-8")
            code, output = run_fixture("bad_sections", "--exemptions",
                                       str(exempt))
        self.assertIn("1 exemptions applied", output)
        # Every other section finding of the fixture still fails.  The
        # "exempted ..." line also names the rule, so count finding
        # lines (rule directly after the indent) instead of substrings.
        self.assertEqual(
            output.count(f"\n  {CHECK.RULE_SECTIONS} "),
            len([f for f in report.findings
                 if f.rule == CHECK.RULE_SECTIONS]) - 1)

    def test_message_pinned_exemption_rejects_other_message(self):
        report = report_for("bad_sections")
        pinned = next(f for f in report.findings
                      if f.rule == CHECK.RULE_SECTIONS)
        target = CHECK.display_path(Path(pinned.path))
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": pinned.rule, "path": target, "line": pinned.line,
                "message": pinned.message + " (never emitted)",
                "reason": "entry whose message matches no finding",
            }]}), encoding="utf-8")
            code, output = run_fixture("bad_sections", "--exemptions",
                                       str(exempt))
        self.assertEqual(code, 1)
        self.assertIn("0 exemptions applied", output)
        self.assertIn("unused exemption", output)

    def test_multi_sample_run_has_no_phantom_unused_exemptions(self):
        # An exemption matched in one sample's report must not resurface
        # as "unused" against the other samples of the same run (the
        # B1-R6 baseline exposed this: 84 yolo entries turned into 504
        # phantom violations across the seven in-scope samples).
        report = report_for("bad_links")
        pinned = next(f for f in report.findings
                      if f.rule == CHECK.RULE_LINKS)
        target = CHECK.display_path(Path(pinned.path))
        with tempfile.TemporaryDirectory() as tmp:
            exempt = Path(tmp) / "exemptions.json"
            exempt.write_text(json.dumps({"exemptions": [{
                "rule": pinned.rule, "path": target, "line": pinned.line,
                "reason": "multi-sample phantom regression pin (test)",
            }]}), encoding="utf-8")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = CHECK.main([
                    "--sample", str(FIXTURES / "bad_links"),
                    "--sample", str(FIXTURES / "bad_sections"),
                    "--exemptions", str(exempt),
                ])
        output = stdout.getvalue()
        self.assertEqual(code, 1)  # bad_sections findings remain
        self.assertIn("1 exemptions applied", output)
        self.assertNotIn("unused exemption", output)


class CanonicalizationTests(unittest.TestCase):
    def test_parser_default_forms(self):
        self.assertEqual(CHECK.canon_parser_default(None), "null")
        self.assertEqual(CHECK.canon_parser_default(True), "true")
        self.assertEqual(CHECK.canon_parser_default(False), "false")
        self.assertEqual(CHECK.canon_parser_default([0]), "[0]")
        self.assertEqual(CHECK.canon_parser_default(5), "5")
        self.assertEqual(CHECK.canon_parser_default("auto"), "auto")
        relative = (CHECK.REPO_ROOT / "samples" / "vision" / "resnet")
        self.assertEqual(
            CHECK.canon_parser_default(str(relative / "model" / "m.bin")),
            "samples/vision/resnet/model/m.bin")
        outside = "/definitely/not/in/the/repo/model.bin"
        self.assertEqual(CHECK.canon_parser_default(outside), outside)

    def test_readme_default_forms(self):
        self.assertEqual(CHECK.canon_readme_default("`null`"), "null")
        self.assertEqual(CHECK.canon_readme_default("NONE"), "null")
        self.assertEqual(CHECK.canon_readme_default("`5`"), "5")
        self.assertEqual(CHECK.canon_readme_default("[0]"), "[0]")


class ReportTests(unittest.TestCase):
    def test_json_report_file_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            code, _ = run_fixture("bad_links", "--report", str(report_path),
                                  "--format", "json")
            self.assertEqual(code, 1)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["tool"], "sample-contract")
        self.assertEqual(payload["summary"]["violations"], 3)
        self.assertEqual(payload["summary"]["samples"], 1)
        rules = {f["rule"]
                 for sample in payload["samples"]
                 for f in sample["findings"]}
        self.assertEqual(rules, {CHECK.RULE_LINKS})


class GoldenRuleSetTests(unittest.TestCase):
    def test_vision_missing_evaluator_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "vision" / "demo"
            sample.mkdir(parents=True)
            report = CHECK.SampleReport(path=str(sample))
            CHECK.check_vision_evaluator_dir(report, sample)
            self.assertEqual(len(report.findings), 1)
            self.assertEqual(report.findings[0].rule, CHECK.RULE_DIR_EVALUATOR)

    def test_readme_style_catches_wall_of_text_benchmark_table_and_ai_jargon(self):
        content = (
            "[English](README.md) | 简体中文\n\n"
            "# Demo\n\n"
            + ("这是一段很长很长的说明文字用来测试段落长度上限是否能够准确拦截超长文字墙。") * 8
            + "\n\n"
            "该结果不代表视频流水线吞吐，状态为 host-verified。\n\n"
            "| 模型 | 延迟 (ms) | FPS |\n"
            "| --- | --- | --- |\n"
            "| v1 | 10 | 100 |\n"
            "| v2 | 20 | 50 |\n"
            "| v3 | 30 | 33 |\n"
            "| v4 | 40 | 25 |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            readme = Path(tmp) / "README_cn.md"
            readme.write_text(content, encoding="utf-8")
            report = CHECK.SampleReport(path=tmp)
            CHECK.check_readme_style(report, readme, is_root=True)
        messages = [f.message for f in report.findings]
        self.assertTrue(any("prose paragraph" in m for m in messages))
        self.assertTrue(any("benchmark table" in m for m in messages))
        self.assertTrue(any("host-verified" in m for m in messages))
        self.assertTrue(any("不代表视频流水线吞吐" in m for m in messages))

    def test_code_docstring_and_comment_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "vision" / "demo"
            py_dir = sample / "runtime" / "python"
            cpp_dir = sample / "runtime" / "cpp" / "src"
            py_dir.mkdir(parents=True)
            cpp_dir.mkdir(parents=True)
            bad_py = (
                "# license\n" * 15
                + "class Demo:\n"
                + "    def preprocess(self, x):\n"
                + "        '''One line.'''\n"
                + "        return x\n"
                + ("x = 1\n" * 65)
            )
            (py_dir / "model.py").write_text(bad_py, encoding="utf-8")
            bad_cpp = "// license\n" * 15 + ("int a = 0;\n" * 65)
            (cpp_dir / "model.cpp").write_text(bad_cpp, encoding="utf-8")
            report = CHECK.SampleReport(path=str(sample))
            CHECK.check_code_docstrings(report, sample)
            CHECK.check_code_comments(report, sample)
        rules = [f.rule for f in report.findings]
        self.assertIn(CHECK.RULE_CODE_DOCSTRING, rules)
        self.assertEqual(rules.count(CHECK.RULE_CODE_COMMENTS), 2)

    def test_trailing_comments_cc_and_doxygen_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "llm" / "demo"
            cpp_dir = sample / "runtime" / "cpp" / "src"
            cpp_dir.mkdir(parents=True)
            # Trailing comments count; Doxygen /** lines do not count as body comments.
            good_cpp = (
                "// Copyright header\n"
                "/** @brief Doxygen doc */\n"
                + ("int x = 1;\n" * 60)
                + "int a = 1; // step one\n"
                + "int b = 2; // step two\n"
                + "int c = 3; // step three\n"
            )
            (cpp_dir / "good.cpp").write_text(good_cpp, encoding="utf-8")
            bad_cc = (
                "// Copyright header\n"
                "/** @brief doc 1 */\n/** @brief doc 2 */\n/** @brief doc 3 */\n"
                + ("int y = 0;\n" * 65)
            )
            (cpp_dir / "bad.cc").write_text(bad_cc, encoding="utf-8")
            report = CHECK.SampleReport(path=str(sample))
            CHECK.check_code_comments(report, sample)
        self.assertEqual(len(report.findings), 1)
        self.assertTrue(report.findings[0].path.endswith("bad.cc"))

    def test_golden_arch_golf_legacy_alias_and_cpp_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "vision" / "demo"
            py_dir = sample / "runtime" / "python"
            cpp_inc = sample / "runtime" / "cpp" / "inc"
            cpp_src = sample / "runtime" / "cpp" / "src"
            for d in (py_dir, cpp_inc, cpp_src):
                d.mkdir(parents=True)
            (py_dir / "model.py").write_text(
                "from .cli import resolve\n"
                "from samples.vision.other.runtime.python.x import y\n"
                "class Demo:\n"
                "    def pre_process(self, x):\n"
                "        a = 1; b = 2\n"
                "        return a + b\n",
                encoding="utf-8",
            )
            (cpp_inc / "model.hpp").write_text(
                '#include "dnn/hb_dnn.h"\n', encoding="utf-8"
            )
            (cpp_src / "model.cpp").write_text(
                '#include <iostream>\nvoid f() { std::cerr << "hi"; }\n',
                encoding="utf-8",
            )
            (cpp_src / "main.cpp").write_text(
                "auto t = std::chrono::steady_clock::now();\n",
                encoding="utf-8",
            )
            (sample / "runtime" / "cpp" / "CMakeLists.txt").write_text(
                "add_library(x ../../../other/runtime/cpp/src/b.cpp)\n",
                encoding="utf-8",
            )
            report = CHECK.SampleReport(path=str(sample))
            CHECK.check_code_quality_and_arch(report, sample)
            CHECK.check_cpp_contract(report, sample)
        rules = {f.rule for f in report.findings}
        self.assertIn(CHECK.RULE_NO_LEGACY_ALIAS, rules)
        self.assertIn(CHECK.RULE_NO_GOLF, rules)
        self.assertIn(CHECK.RULE_ARCH_BOUNDARY, rules)
        self.assertIn(CHECK.RULE_CPP_CONTRACT, rules)

    def test_llm_benchmark_table_and_non_sample_guides_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            llm = Path(tmp) / "llm" / "g4"
            llm.mkdir(parents=True)
            readme = llm / "README.md"
            readme.write_text(
                "English | [简体中文](README_cn.md)\n\n# G4\n\n"
                "| Profile | TTFT (ms) | Decode (token/s) | Memory (GB) |\n"
                "| --- | --- | --- | --- |\n"
                "| a | 1 | 2 | 3 |\n| b | 1 | 2 | 3 |\n"
                "| c | 1 | 2 | 3 |\n| d | 1 | 2 | 3 |\n",
                encoding="utf-8",
            )
            report = CHECK.SampleReport(path=str(llm))
            CHECK.check_readme_style(report, readme, is_root=True)
            CHECK.check_vision_evaluator_dir(report, llm)
            self.assertTrue(any(f.rule == CHECK.RULE_README_STYLE for f in report.findings))
            self.assertTrue(any(f.rule == CHECK.RULE_DIR_EVALUATOR for f in report.findings))

            guides = Path(tmp) / "vla" / "guides"
            guides.mkdir(parents=True)
            (guides / "act.md").write_text("# ACT\n", encoding="utf-8")
            templates = CHECK.load_template_anchors(
                CHECK.REPO_ROOT / "docs/sample-standards/templates")
            g_report = CHECK.run_sample(guides, templates, "static",
                                        rule_set="golden", gitmodule_paths=set())
            self.assertEqual(g_report.findings, [])
            self.assertEqual(len(g_report.skips), 1)
            self.assertEqual(g_report.skips[0].rule, CHECK.RULE_SCOPE)


if __name__ == "__main__":
    unittest.main()
