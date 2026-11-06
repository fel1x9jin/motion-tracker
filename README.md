# motion_tracker —— 视频运动物体：框出 · 计数 · 轨迹 · 速度 · 方向

拍一段视频丢进去，自动输出：

- **标注视频**：每个会动的东西都用方框框出来，带编号（#1、#2…）、实时速度、方向箭头、运动轨迹尾巴；左上角实时显示总数
- **计数**：一共出现过多少个运动物体、同一时刻最多几个；可选**越线计数**（画一条线，统计往两个方向各穿过多少个）
- **速度 / 方向**：默认单位是像素/秒；做一次简单标定后输出 **m/s、km/h**
- **数据文件**：逐帧数据 CSV、汇总 JSON、所有物体轨迹的总览图——方便你后面接到自己的系统里

固定机位（三脚架）和**手持拍摄**都支持：程序会自动估计镜头的晃动/平移并抵消掉，速度和轨迹是相对场景的。
也可以直接接**电脑摄像头**实时看（运动物体或人脸）。

![轨迹总览](demo/demo_trajectories.png)

---

## 1. 安装

需要 Python 3.9+。

```bash
pip install -r requirements.txt          # opencv-python, numpy, scipy
```

推荐再装一个 **ffmpeg**（Mac：`brew install ffmpeg`；Windows：官网下载后加到 PATH）。
有 ffmpeg 时输出的视频是 H.264（手机、浏览器、剪映都能直接打开），并且**保留原视频的声音**；没有也能跑，只是视频格式兼容性差一些。

可选：要用 YOLO 按类别识别（只数人、只数车……）再装：

```bash
pip install ultralytics                  # 会顺带装 PyTorch；第一次运行自动下载 yolov8n.pt（约 6MB）
```

## 2. 电脑摄像头实时（最简单）

**Windows 双击就能用：**
- `camera_face.bat` —— 摄像头 + **人脸**：框出你的脸，显示编号、移动速度、方向箭头和轨迹
- `camera_motion.bat` —— 摄像头 + **任何在动的东西**

弹出窗口就是实时画面，按 **q** 或 **Esc**（或点窗口右上角 ×）结束。结束后数据在 `output\camera\`。

命令行也一样：

```bash
python motion_tracker.py 0 --detector face           # 人脸
python motion_tracker.py 0                           # 运动物体
python motion_tracker.py 0 --detector face --record  # 顺便把标注画面录成视频
```

- 画面默认像照镜子一样左右翻转（你往右动，画面里也往右）；不想翻转加 `--no-mirror`
- `0` 是第一个摄像头；外接摄像头试试 `1`
- 打不开摄像头：先关掉微信视频、腾讯会议、浏览器里占用摄像头的页面

**人脸模型**：程序自带 `models/haarcascade_frontalface_default.xml`（正脸效果好、侧脸弱），不用下载。
想要更准（侧脸、暗光、戴口罩眼镜都更稳），把 OpenCV 官方的 YuNet 模型
[face_detection_yunet_2023mar.onnx](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)（约 230KB）
放进 `models` 文件夹，程序会自动改用它（第一次运行也会尝试自动下载）。

## 3. 处理视频文件

```bash
python motion_tracker.py test.mp4
```

结果在 `output/test/` 里：

| 文件 | 内容 |
|---|---|
| `annotated.mp4` | 标注好的视频（框 + 编号 + 速度 + 方向箭头 + 轨迹） |
| `tracks.csv` | 逐帧数据：每一帧、每个物体的位置、框、速度、方向（Excel 可直接打开） |
| `summary.json` | 汇总：总数、每个物体的出现时间、路程、平均/峰值速度、主方向、完整轨迹 |
| `trajectories.png` | 所有物体完整轨迹的总览图（圆圈 = 起点，箭头 = 终点） |

更多例子：

```bash
# 只数人和车（YOLO）
python motion_tracker.py test.mp4 --detector yolo --classes person,car

# 越线计数：在画面上画一条线（像素坐标），统计两个方向各穿过多少个
python motion_tracker.py test.mp4 --line 0,600,1920,600

# 速度换算成 km/h：告诉程序画面上两个点之间的真实距离（这里是 10 米）
python motion_tracker.py test.mp4 --calib 200,900,1700,900,10

# 俯拍人群、远处的球这种"又小又密"的画面
python motion_tracker.py test.mp4 --small

# 长视频想快一点：每 2 帧处理 1 帧
python motion_tracker.py test.mp4 --stride 2
```

> **Windows 注意**：视频文件名先用英文（如 `test.mp4`）。另外 Windows 默认隐藏扩展名，
> 改名时只输入 `test`，不然会变成 `test.mp4.mp4`。

### 怎么知道 --line / --calib 的坐标？

```bash
python motion_tracker.py test.mp4 --grid
```

会导出一张带坐标网格的首帧图 `output/test/grid_first_frame.png`，直接读格子上的数字就行。

**标定小技巧**：选画面里一个已知长度的东西，比如球场边线、斑马线、一辆车的车长、地砖。
在 grid 图上找到它两端的像素坐标，加上真实长度（米），就是 `--calib x1,y1,x2,y2,米`。

## 4. 三种检测方式怎么选

| | `motion`（默认） | `face` | `yolo` |
|---|---|---|---|
| 能抓什么 | **任何会动的东西**（人、车、球、动物……） | 人脸 | 模型认识的 80 类（person、car、sports ball…） |
| 需要安装 | 只要 OpenCV | 只要 OpenCV（模型已附带） | 要装 ultralytics（含 PyTorch） |
| 速度 | 快 | 快（摄像头实时没问题） | 慢一些（有显卡会快很多） |
| 多个人挨在一起 | 会被当成一个框（粘在一起时） | 每张脸单独一个框 | 每个人单独一个框，计数更准 |
| 不动的东西 | 自动忽略 | 也显示（脸不动也框） | 默认不计数（`--count-static` 才计数） |
| 适合 | 球的轨迹、车流、"画面里什么在动" | 摄像头前的人、视频通话画面 | 数人流、数车、只关心某一类 |

**画面里物体很小很密**（比如高楼俯拍的十字路口、远处的球）：加 `--small`。会用原分辨率处理、把挨着的人分得更开。
人多时视频上自动改成精简样式（细框 + 只标编号 + 短轨迹）。这种画面里左上角 **ON SCREEN（当前人数）** 比累计总数更可信——
人交错时编号会断开重来，累计数会偏多；要精确数人请用 yolo。

## 5. 对接到你自己的系统

### 方式 A：Python 里直接调用（整段视频）

```python
from motion_tracker import track_video

summary = track_video("test.mp4", out_dir="output/job1",
                      detector="motion",                 # 或 "yolo"
                      line=(0, 600, 1920, 600),          # 可选：越线计数
                      meters_per_pixel=10 / 1500)        # 可选：速度换算
print(summary["total_moving_objects"])
for obj in summary["objects"]:
    print(obj["id"], obj["avg_speed_px_s"], obj["main_direction"])
```

`TrackerConfig` 里的任何参数都能这样直接传。

### 方式 B：逐帧处理（摄像头 / 直播流 / 你自己读帧）

```python
import cv2
from motion_tracker import MotionTrackingPipeline, TrackerConfig

cap = cv2.VideoCapture(0)                                  # 摄像头，或 RTSP 地址
pipe = MotionTrackingPipeline(TrackerConfig(), fps=30)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    objects = pipe.update(frame)      # 当前画面里的物体列表
    annotated = pipe.draw(frame)      # 画好的帧，想显示/推流都行
    # objects 示例：
    # [{"id": 4, "label": "object", "box": [493.6, 144.5, 520.4, 220.4], "center": [507.0, 182.5],
    #   "speed_px_s": 56.3, "speed_km_h": null, "direction_deg": 189.0, "direction": "左", ...}]
print(pipe.total_count, pipe.summary())
```

### 方式 C：HTTP 接口（给网站 / 小程序 / 其他语言用）

```bash
python server.py                       # http://localhost:8000
```

浏览器打开 `http://localhost:8000` 就是一个上传测试页面。接口：

| 方法 | 地址 | 说明 |
|---|---|---|
| POST | `/api/track?detector=motion&small=false&line=...&calib=...&classes=...&stride=1` | 请求体就是视频文件本身（detector 可选 motion / face / yolo）。返回 `{"job_id", "status_url"}` |
| GET | `/api/jobs/<job_id>` | `status`: queued / running / done / error，`progress` 0–1；完成后带 `summary` 和 `files` |
| GET | `/api/jobs/<job_id>/files/annotated.mp4` | 下载结果（还有 `tracks.csv`、`summary.json`、`trajectories.png`），视频支持拖动进度条 |

前端（比如 Next.js）调用：

```js
const r = await fetch("http://localhost:8000/api/track?detector=motion", { method: "POST", body: file });
const { status_url } = await r.json();
let job;
do {
  await new Promise(s => setTimeout(s, 1000));
  job = await (await fetch("http://localhost:8000" + status_url)).json();
} while (job.status === "queued" || job.status === "running");
// job.summary.total_moving_objects / job.summary.objects / job.files.video ...
```

已开启 CORS，前端可以跨域直接调用。服务一次处理一个视频（排队），只用标准库，不需要额外安装。

## 6. 输出数据说明

**summary.json**（节选，真实输出；设了 `--line` 时 `line_crossing` 会是 `{"line": [...], "向左": 14, "向右": 14}` 这样）：

```json
{
  "total_moving_objects": 5,
  "max_on_screen": 4,
  "by_label": {"object": 5},
  "camera_moved": false,
  "line_crossing": null,
  "objects": [
    {
      "id": 2, "label": "object",
      "first_seen_s": 0.27, "last_seen_s": 5.87, "duration_s": 5.6,
      "distance_px": 1109.9, "avg_speed_px_s": 198.2, "peak_speed_px_s": 228.5,
      "main_direction": "右", "main_direction_deg": 0.0,
      "distance_m": 11.1, "avg_speed_km_h": 7.1, "peak_speed_km_h": 8.2,
      "trajectory": [[0.267, 164.7, 225.3], [0.3, 171.6, 226.0], "..."]
    }
  ]
}
```

- 坐标单位都是**原视频像素**，`trajectory` 每个点是 `[秒, x, y]`
- 方向：0° = 向右，90° = 向上，180° = 向左，270° = 向下；`main_direction` 是中文八方向
- `peak_speed` 取速度的 95 分位数（去掉偶发跳变）；有标定时才有 `_m`、`_km_h` 字段
- 手持拍摄时，轨迹是"场景坐标"（= 第一帧画面的坐标系，已抵消镜头移动）

**tracks.csv** 每行 = 某一帧里的某个物体：
`frame, time_s, id, label, x1, y1, x2, y2, center_x, center_y, scene_x, scene_y, speed_px_s, speed_m_s, speed_km_h, direction_deg, direction`

## 7. 常用参数

| 参数 | 默认 | 作用 |
|---|---|---|
| `--detector` | motion | motion / person（人，不动也能识别）/ face / yolo |
| `--small` | 关 | 物体很小很密（俯拍人群、远处的球） |
| `--camera` | auto | auto 自动判断 / fixed 三脚架 / moving 手持 |
| `--classes` | 全部 | yolo 只要这些类别，如 `person,car,sports ball` |
| `--line` | — | 越线计数的线 `x1,y1,x2,y2` |
| `--calib` | — | 速度标定 `x1,y1,x2,y2,米`（或用 `--mpp` 直接给每像素多少米） |
| `--sensitivity` | 1.0 | motion 灵敏度：>1 抓更小/更慢的东西（误检也会多），<1 更保守 |
| `--min-area` | 0.0004 | motion 最小物体面积（占画面比例）。**追小球**时调小，如 `0.0001` |
| `--min-move` | 0.5 | 移动超过自身尺寸的多少倍才计数（过滤原地晃动的树叶等） |
| `--min-duration` | 0.3 | 至少出现多少秒才计数 |
| `--max-lost` | 1.0 | 被挡住多少秒内回来还算同一个编号 |
| `--count-static` | 关 | 不动的物体也计数 |
| `--stride` | 1 | 每隔几帧处理一次（2 = 快一倍） |
| `--max-seconds` | — | 只处理前 N 秒（先试效果） |
| `--no-video` | 关 | 只要数据，不输出视频（更快） |
| `--show` | 关 | 边处理边弹窗看（用摄像头时自动打开） |
| `--record` | 关 | 用摄像头时把标注画面录成视频 |
| `--no-mirror` | 关 | 摄像头画面不左右翻转 |

## 8. 拍摄建议 & 已知局限

- **固定机位最准**。手持也可以，但画面里要有足够的背景（墙、地面、树），别让运动物体占满整个画面——程序靠背景判断镜头怎么动。
- **速度精度**：标定只在"标定的那个平面、那个距离"上准。物体离镜头远近差很多时（透视），速度会有偏差；俯拍或侧面平拍最准。
- **motion 模式下挨在一起走的人**会被框成一个（比如两个人并排走一路）。交错走过时程序会尽量保持各自编号，但人很密集的场景会有少量多数/少数。数人建议用 yolo 模式。
- **很小的物体**（远处的球）可能低于最小面积被过滤：调小 `--min-area`、调大 `--sensitivity`。
- 第一帧就在动的物体，前 1 秒左右框可能偏大（背景还在学习）。

## 9. 门店运营分析（咖啡店 / 餐厅）：`cafe_monitor.py`

摄像头画面里的人分成**员工（蓝框）**和**顾客（绿框）**，统计：

| | 内容 |
|---|---|
| 顾客 / 座位 | 每张桌现在几人、这一桌坐了多久（绿 → 黄 → 红）、一天翻台几次、平均停留、同时在店最多几人 |
| 员工 | 在岗（在吧台工作区）、桌边服务、其他区域 各多久；去桌边服务几次；长时间原地未走动 |
| 提醒 | 吧台没人、店里又有顾客，超过 N 秒 → 画面红条提醒 + 记录 |
| 输出 | `report.html`（中文日报，老板直接打开看）、`seats.csv` / `staff.csv` / `events.csv`、标注视频、`summary.json` |

**怎么区分员工和顾客**（两种同时生效，满足一种就算员工）：
1. **工服颜色**：员工穿统一颜色的围裙/上衣（`--uniform orange|red|yellow|green|blue|black|white|brown`，或者在 setup 里按 U 再点一下员工衣服取色）
2. **区域**：在吧台/柜台后面（员工专属的工作区）待满几秒的人

不做人脸识别：系统只知道"是员工还是顾客"，不知道"是谁"。员工编号是临时的，同一个人被挡住后可能换编号，所以看**总时长**。

### 使用步骤

```bash
# 1. 划区域（只需要一次）：在画面上点出吧台和每张桌子，存成 zones.json
python cafe_monitor.py setup test.mp4        # 录像
python cafe_monitor.py setup 0               # 电脑摄像头
#   W 新建吧台区   S 新建座位   鼠标点角   ENTER 完成一个区域
#   U 然后点员工衣服 = 设定工服颜色   Z 撤销   Q 保存退出

# 2. 分析录像
python cafe_monitor.py run test.mp4 --zones zones.json --start-time 08:30

# 3. 实时看摄像头（报告每分钟自动更新）
python cafe_monitor.py run 0 --zones zones.json
python cafe_monitor.py run "rtsp://用户名:密码@192.168.1.64:554/stream1" --zones zones.json
```

Windows 双击：`cafe_setup.bat`（把录像拖到它上面，或直接双击用摄像头）→ `cafe_live.bat`（摄像头实时）。

### 中文界面
画面文字和日报默认是中文（`--lang en` 切换成英文）。默认区域名自动显示成中文：`BAR` → 吧台，`T1` → 1号桌；自己起的名字（如"后区"、"包间外"）原样显示。
画面上显示中文需要 Pillow（`pip install pillow`）和系统字体（Windows 自带微软雅黑即可），没有的话自动退回英文。
画面很小的录像（比如 640×360）输出时会自动放大到 1280 宽，标签更清楚。

### 试点实验：测准确率
```bash
python cafe_monitor.py check output/cafe_test                         # 生成《人工记录.csv》模板
python cafe_monitor.py check output/cafe_test --truth 人工记录.csv     # 人工记录 vs 系统结果
```
人工记录表里填每桌的入座 / 离开时间（播放器上的时间；用 `--clock` 则填画面上的钟点，分析时需加 `--start-time`），
"吧台无人"的时间段也可以记。输出桌次识别率、准确率、停留时长误差、吧台无人逐秒一致率，以及逐桌对比明细 `accuracy.csv`。
Excel 另存的 CSV（GBK 编码）也能读。

### 试点材料包（可打印）
- `docs/试点材料包_中文.pdf`：试点流程、从监控导出录像、员工告知书、店内监控提示牌、人工记录表、老板访谈问题

常用参数：`--uniform` 工服颜色、`--idle 120` 员工原地不动多少秒算"长时间未走动"、`--alert 60` 吧台没人多少秒提醒、
`--seat-grace 30` 座位空多久算这桌结束、`--blur-faces` 输出视频给人脸打码、`--fps 10` 每秒分析几帧、
`--model yolox_tiny.onnx` 更准的模型（首次自动下载约 20MB）、`--imgsz 640` 远处的人更准。
这些也可以写在 zones.json 的 `"settings"` 里。

### 识别模型
用的是 **YOLOX**（旷视开源，**Apache 2.0 协议，可以商用**），通过 OpenCV 运行，**不需要装 PyTorch**。
模型 `models/yolox_nano.onnx` 只有 3.6MB，普通电脑每帧 20–60 毫秒。
（注意：ultralytics 的 YOLOv8/YOLO11 是 AGPL 协议，闭源商用要买授权，所以这里没用它。）

### 能做准的和做不准的
- **准**：有没有人、在哪个区域、待了多久、座位占用和翻台、吧台有没有人。
- **有误差**：人挤在一起、被柱子/别人挡住时；同一个员工会换编号（看总时长没问题）。
- **做不到**：判断员工是不是"在偷懒"——原地不动可能是在做咖啡、看单、等机器；数不出做了几杯咖啡（要接收银系统数据）。
  报告里只给客观时长，由老板自己判断。`--phone`（疑似看手机）是实验功能，天花板摄像头基本看不清，默认关。

### 在西班牙 / 欧盟使用前必须做的
- **提前书面告知员工**有摄像头和这套统计、用途是什么；征求员工代表意见更稳妥。
- 店里**张贴监控提示牌**（写明负责人和如何行使数据权利）。
- **休息室、更衣室、洗手间**绝对不能装。
- 录像和数据**一般 1 个月内删除**（除非用于证明违法行为）。
- 用 AI 监控、评价员工表现，在欧盟 AI 法案里属于**高风险**：按 2026 年 7 月生效的修订，相关义务从 **2027 年 12 月 2 日**起适用。
- 本工具不是法律意见；正式卖给商家前，建议找当地律师/数据保护顾问确认。

演示素材：`classroom.mp4`、`worker-zone-detection.mp4` 来自 Intel IoT DevKit sample-videos（CC BY 4.0）。

## 10. 网球单打打法画像（本地）：`python -m tennis_style`

固定在底线后方、单打全场入镜的视频，可以在浏览器里标定场地、指定一名球员、手工记录击球，并导出能核对的中文报告。默认是空白页，不自带比赛。击球是人工标注，不估计球速或旋转。真实网球视频上的准确性尚未验证。

完整步骤（含把 Python 环境装到 G 盘的 PowerShell 命令）见 [tennis_style/README.md](tennis_style/README.md)。Windows 也可以双击 `tennis.bat`。

```powershell
G:\motion-tracker-venv\Scripts\python.exe -m tennis_style
```

浏览器打开 http://127.0.0.1:8765/ 。这个入口不改 `motion_tracker.py`、`cafe_monitor.py`、`server.py` 的原有用法。

## 11. 原理（简述）

1. **镜头运动估计**：画面均匀取特征点 → 光流跟踪 → RANSAC 拟合相似变换，抵消手抖和平移
2. **检测**：motion = 背景建模 MOG2（镜头稳定时）/ 对齐后的三帧差分（镜头在动时）；`--small` 模式下先稳像再做背景建模；
   face = YuNet 或 Haar 人脸模型；yolo = ultralytics
3. **追踪**：卡尔曼滤波（恒速模型）+ 匈牙利算法匹配，结合位置、框重叠、颜色直方图；
   处理遮挡、"几个人粘成一团又分开"、快速物体反弹等情况
4. **速度** = 最近 0.5 秒在场景坐标里的位移 ÷ 时间；**越线** = 轨迹线段和计数线段求交

## 文件

```
motion_tracker.py   核心：检测 + 追踪 + 计数 + 速度 + 输出（命令行 / Python 接口）
server.py           HTTP 接口 + 上传测试页（只用标准库）
camera_face.bat     Windows 双击：摄像头 + 人脸
camera_motion.bat   Windows 双击：摄像头 + 运动物体
cafe_monitor.py     门店运营分析：员工在岗 / 顾客座位时长 / 吧台无人提醒
tennis_style/       网球单打打法画像（本地网页，不改上面三个入口）
tennis.bat          Windows：打开网球打法画像
cafe_setup.bat      Windows：划吧台和座位区域
cafe_live.bat       Windows 双击：摄像头实时门店分析
models/             模型：yolox_nano.onnx（人体识别，Apache 2.0）、Haar 人脸模型
requirements.txt
demo/               示例输出（OpenCV 自带的行人测试视频 vtest.avi）
```
