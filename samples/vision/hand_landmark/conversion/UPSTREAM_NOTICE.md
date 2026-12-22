# MediaPipe Hand Landmarker

Google and the MediaPipe Authors distribute [MediaPipe](https://github.com/google-ai-edge/mediapipe)
under [Apache-2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
See the [Hand Landmarker model page](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
and the [version 1 float16 task bundle](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task).
Retain the applicable license and notices when redistributing derived graphs.
This sample contains conversion code only. The exporter promotes constants to float32,
changes layout and operator representation, and drops the world-coordinate head.
The following SHA-256 pins identify the downloaded bytes and archive members.

| File | SHA-256 |
| --- | --- |
| hand_landmarker.task | fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1 |
| hand_detector.tflite | 945f713bc23570bd4ed60f848c401dc8eaf95713183d43ba14cf12e467d27a7d |
| hand_landmarks_detector.tflite | 6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9 |
