# 《平凡之路》自制动画 MV

一趟火车，一个人从少年坐到白发。

5 分 02 秒，1080p，30 fps。全部画面由代码画成，没有用图片或视频素材。非官方作品。

| | |
|---|---|
| ![](docs/01_drawing.jpg) | ![](docs/02_mountains.jpg) |
| ![](docs/03_city.jpg) | ![](docs/04_storm.jpg) |
| ![](docs/05_tunnel.jpg) | ![](docs/06_everyday.jpg) |
| ![](docs/07_wheat.jpg) | ![](docs/08_road.jpg) |

## 运行

需要 Python 3（在 3.13 上测试过）、gcc、ffmpeg（带 libass）、cairo 和 Noto Serif CJK 字体。Ubuntu：

```bash
sudo apt install gcc ffmpeg libcairo2 fonts-noto-cjk fonts-noto-cjk-extra
pip install -r requirements.txt
```

把歌曲放进 `input/`（见 [input/README.md](input/README.md)），然后：

```bash
python make.py all
```

成片在 `out/pingfanzhilu_mv.mp4`。双核机器上，画长卷约 2 分钟，渲染约 40 分钟。渲染可以中断，重跑会跳过已完成的片段。

只想看某几个画面，不用渲染整片，参数是第几拍：

```bash
python make.py prepare
python make.py paint
python make.py still 88 207 361.3
```

## 怎么做出来的

**画笔**（`src/native/paint.c`、`src/painting.py`）：先用 cairo 画出平涂的形状，再用几万笔带笔毛纹理的笔触把它重画一遍，得到水粉的质感。

**窗外的世界**（`src/scrolls_*.py`）：每一层都是一张很长的画卷，按远近用不同速度拉过去。整趟旅程排在同一条坐标轴上，所以他每一步落在哪座山、哪栋楼，是先算好拍子再画上去的。

**卡点**（`src/audio.py`、`src/core.py`）：整首歌正好 84 BPM。副歌的落点跟着鼓型走，底鼓在每小节第 1 拍和第 3 拍的后半拍，军鼓在第 2、第 4 拍。电线杆、隧道灯、街上的人也都按拍子动。

**小红人**（`src/core.py` 的 `Runner`）：每段路写成一串动作，例如 `("leap", 80, 82.5, 300), ("run", 82.5, 84)`，依次是动作、起止拍，跳跃再加一个高度。脚用反向运动学锁在地面上，围巾是一条实时模拟的布链。

**车里人的右臂**（`src/arm.py`）：一副小的三维骨架，从肩、肘、腕到每个指节，再投影成平面来画。

**合成**（`src/native/comp.c`、`src/scenes_*.py`）：逐帧叠画卷、人物、车厢和灯光。

| 时间 | 段落 | 代码 |
|---|---|---|
| 0:00–2:17 | 车站、窗上画小人、副歌一、黄昏、城市、暴雨 | `scenes_a.S1` |
| 2:17–3:01 | 隧道 | `scenes_b.TUN` |
| 3:01–4:09 | 冬天的平原、普通人的日子 | `scenes_b.DAY` |
| 4:09–4:34 | 麦田里的人海 | `scenes_b.SEA` |
| 4:34–5:02 | 下车 | `scenes_b.END` |

## 版权

《平凡之路》由朴树演唱，词曲和录音的权利归原权利人所有。仓库里不包含歌曲音频和歌词，公开发布成片前请自行取得授权。
