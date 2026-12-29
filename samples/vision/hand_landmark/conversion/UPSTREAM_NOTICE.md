# MediaPipe Hand Landmarker

Google and the MediaPipe Authors distribute [MediaPipe](https://github.com/google-ai-edge/mediapipe)
under [Apache-2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
See the [Hand Landmarker model page](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
and the [version 1 float16 task bundle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).
Retain the applicable license and notices when redistributing derived graphs.
This sample does not redistribute upstream TFLite binaries; its conversion
scripts download and verify the pinned archive, promote constants to float32,
change layout and operator representation, and drop the world-coordinate head.
The following SHA-256 pins identify the downloaded bytes and archive members.

| File | SHA-256 |
| --- | --- |
| hand_landmarker.task | fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 |
| hand_detector.tflite | 945f713bc23570bd4ed60f848c401dc8eaf95713183d43ba14cf12e467d27a7d |
| hand_landmarks_detector.tflite | 6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9 |

## Model license

The Full task bundle, including the palm detector and hand landmark model,
is distributed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).
Google's Hand Landmarker page links to the
[LiteRT Full model repository](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/tree/74806d5014cdd5bd6ce94a80a0e4e93ae4cf2f9b).
The [pinned task file](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/74806d5014cdd5bd6ce94a80a0e4e93ae4cf2f9b/hand_landmarker.task)
matches the version 1 bundle above byte for byte.
See “Licensed under” on page 2 of the
[Google model card](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/74806d5014cdd5bd6ce94a80a0e4e93ae4cf2f9b/Model%20Card%20Hand%20Tracking%20%28Lite_Full%29%20with%20Fairness%20Oct%202021.pdf)
(SHA-256 `43127ff8a92e22717f0d8c30dab3efef4641a29cbf50b15ae3de001be94ab76b`).

The published deployment graphs use post-training quantization. The X5 palm graph
also splits selected PReLU slopes and expands four depthwise convolutions.
Include the [license text](../../../../LICENSE) and applicable notices with
redistributions. Evaluation datasets and example photographs have separate terms.
