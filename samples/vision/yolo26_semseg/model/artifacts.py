"""Published YOLO26 SemSeg digests and byte counts keyed by board and filename."""

BASE_URL = "https://model-zoo-web.oss-cn-beijing.aliyuncs.com"
ASSETS = {
    "x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin": (
        "f19f4907163c655be5e9bd259dd265466d9882e2046d7ff97db627f806ffc085",
        2624126,
    ),
    "x5/yolo26s-sem-ade20k.bpu_bayese_640x640_nv12.bin": (
        "539ede2a279ff38f476bb009d1c1df14eec626f3ce2a7b2063e503b4e1b5b2a7",
        7342721,
    ),
    "x5/yolo26m-sem-ade20k.bpu_bayese_640x640_nv12.bin": (
        "4c51d270c07aa733a71ae9bbd5a33393f8c0d3ed4e507d649e62759458cdd2ca",
        14355073,
    ),
    "x5/yolo26l-sem-ade20k.bpu_bayese_640x640_nv12.bin": (
        "8420ec3b4d04b4d6b9f5b30883cfe40938177e207ffcb79572a9c5b2d7f8ac34",
        18483841,
    ),
    "x5/yolo26x-sem-ade20k.bpu_bayese_640x640_nv12.bin": (
        "9b41ddd1e2c6b9b600bae7505d7c0c9e6bae9c585ff33d77e2c6f2b40262a33c",
        38603393,
    ),
    "s100/yolo26n-sem-ade20k.bpu_nashe_640x640_nv12.hbm": (
        "b25e0f38bdc3df4b923088a5e083b5e2bc8b497a78557cf84fffac038d0be808",
        7157088,
    ),
    "s100/yolo26s-sem-ade20k.bpu_nashe_640x640_nv12.hbm": (
        "bbb524983aaf728202abca6a98b89c6708caeb8d66566a25e3eb2c5e723b86a6",
        12122424,
    ),
    "s100/yolo26m-sem-ade20k.bpu_nashe_640x640_nv12.hbm": (
        "660b29079042f4c2fb1e3405c32d8b8ff1dc527297c62c294a1062f94f673ca3",
        20351176,
    ),
    "s100/yolo26l-sem-ade20k.bpu_nashe_640x640_nv12.hbm": (
        "06bc7ca9e00fa65b72f99462902bf783ba4da11156d2bd9206c8445fc01bc007",
        25172168,
    ),
    "s100/yolo26x-sem-ade20k.bpu_nashe_640x640_nv12.hbm": (
        "7ec610540b6a57818741d0bf9b205b96f8a770c7bfa177c12313c87193f4f6a7",
        46853064,
    ),
    "s100p/yolo26n-sem-ade20k.bpu_nashm_640x640_nv12.hbm": (
        "9eff646ea7035a21d8784f735e056207b19aa834c3cc598216868f494d686a3f",
        7364176,
    ),
    "s100p/yolo26s-sem-ade20k.bpu_nashm_640x640_nv12.hbm": (
        "1ef3ca1e181facd3aa7cf9ba47f0418d93662508101ec1a70d15cada52888243",
        12182880,
    ),
    "s100p/yolo26m-sem-ade20k.bpu_nashm_640x640_nv12.hbm": (
        "585fe135e5bf7466fc3b5d4049041ed7e0cc8f8821f336d283109a9cc5b2f42e",
        20279240,
    ),
    "s100p/yolo26l-sem-ade20k.bpu_nashm_640x640_nv12.hbm": (
        "679436e053bf7c2a78950b0e0347ff81b5682f542d40c9af7d6cd023a64699d8",
        25040840,
    ),
    "s100p/yolo26x-sem-ade20k.bpu_nashm_640x640_nv12.hbm": (
        "b684fc83851322fd063d1d4cb23cbcec2e0abdc872ed7938095ae721d678044d",
        47268552,
    ),
    "s600/yolo26n-sem-ade20k.bpu_nashp_640x640_nv12.hbm": (
        "2b2419a49d861b093557cb87d42aa6e0447426949fa754baab214c37f302d8c6",
        3407056,
    ),
    "s600/yolo26s-sem-ade20k.bpu_nashp_640x640_nv12.hbm": (
        "82bd1343860218f342e073b1282be55ff692b42dc1328e141a13045a2baa7c6e",
        8482600,
    ),
    "s600/yolo26m-sem-ade20k.bpu_nashp_640x640_nv12.hbm": (
        "3286978105bb26abce4e317e4df23ad3cc10bd5ed9f85f0b88d173e90d72718a",
        17085360,
    ),
    "s600/yolo26l-sem-ade20k.bpu_nashp_640x640_nv12.hbm": (
        "1bc1519c0505b06cd9bd6ab8912652fc8fc549fe017fa215d658cc1285b51e4d",
        22167920,
    ),
    "s600/yolo26x-sem-ade20k.bpu_nashp_640x640_nv12.hbm": (
        "1f01b7fe66549fb1a38392da98193fa6856e46ac842f2d29d9a928b0c49eef9f",
        44793864,
    ),
}


def describe(path):
    """Return the public URL, SHA-256 and length for a resolved model path."""
    board = path.parent.name
    digest, size = ASSETS[f"{board}/{path.name}"]
    return f"{BASE_URL}/rdk_{board}/yolo26_semseg/{path.name}", digest, size


def show(path):
    """Display the selected release and its installation path."""
    url, digest, size = describe(path)
    print(f"{url} sha256={digest} size_bytes={size} {path}")
