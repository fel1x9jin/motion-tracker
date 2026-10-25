# 第三方组件与素材 / Third-party notices

| 组件 | 用途 | 协议 |
|---|---|---|
| [OpenCV](https://opencv.org/) | 图像处理、视频读写、DNN 推理 | Apache License 2.0 |
| [NumPy](https://numpy.org/) / [SciPy](https://scipy.org/) | 数值计算、匈牙利算法 | BSD 3-Clause |
| `models/yolox_nano.onnx` — [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)（Megvii） | 人体 / 物体识别 | Apache License 2.0（见 `models/YOLOX_LICENSE.txt`） |
| `models/haarcascade_frontalface_default.xml` — OpenCV | 人脸检测（备用） | Intel License Agreement（见文件头） |
| YuNet（首次运行人脸模式时自动下载，不在仓库内）— [OpenCV Zoo](https://github.com/opencv/opencv_zoo) | 人脸检测 | MIT |

## 演示素材

- `demo/demo_fixed_camera.mp4`、`demo/demo_handheld_shake.mp4` 等：由 OpenCV 示例视频 `vtest.avi`（[opencv/opencv](https://github.com/opencv/opencv)，Apache 2.0）处理生成。
- `demo/cafe_demo_guests.mp4`、`demo/cafe_demo_staff.mp4`：由 Intel IoT DevKit
  [sample-videos](https://github.com/intel-iot-devkit/sample-videos) 中的 `classroom.mp4`、`worker-zone-detection.mp4`
  处理生成，原视频采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 协议，© Intel Corporation。
