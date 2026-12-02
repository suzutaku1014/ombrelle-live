# ombrelle-live — 現実を印象派に変換するリアルタイム処理系

Web カメラの映像を、単眼深度推定とオプティカルフローで駆動して印象派絵画へ変換する。

OpenCV (取り込み・フロー) → PyTorch/MPS (単眼深度・自作蒸留モデル) → OpenGL/GLSL (筆触レンダリング)

![demo](docs/images/demo.gif)


### 実写

 白い壁 / 暗い天井 / 机

| | |
|---|---|
| ![p1](docs/images/real_portrait_wall.png) | ![p2](docs/images/real_portrait_ceiling.png) |

![desk](docs/images/real_desk.png)

`brush 1.6 / split 0.60 / chroma 1.30 / inject 0.28 / haze 0.35`


## この作品の出発点

`reference/ombrelle_v11_3.frag` は、モネ《日傘をさす女(右向き)》1886 の翻案として書かれた
手続き型 GLSL 実装。丘・空・雲・風・花びらをすべて数式で生成し、その上に楕円の筆触を
乗せる。このシェーダには検証済みの法則がコメントとして残されている:

> 絵の層のパラメータ(筆サイズ/色相/彩度)は depth の関数にする。

## パイプライン

```
[取り込みスレッド]  OpenCV VideoCapture ─→ 最新フレーム1枚だけ保持 (キューに溜めない)
                                            │
[メインスレッド]  Farneback フロー (320x180, 空間ブラー + 時間EMA) ─→ RG16F テクスチャ
                                            │
[推論スレッド]    単眼深度 (teacher | 自作student) ─→ 非対称EMA正規化 ─→ R16F テクスチャ
                                            │  
[メインスレッド]  moderngl: uCam / uDepth / uFlow
                  → brush.frag (楕円筆触 + 等輝度色彩分割 + 花びら + 深度オクルージョン)
                  → 内部解像度 FBO → ウィンドウへ提示
```
## 自作蒸留モデル

既製の Depth Anything V2 Small を教師にして疑似ラベルを自動生成し、
MobileNetV3-Small ベースの小型モデルを自分で学習させた。

```bash
uv run python -m train.collect  --source cam:0 --seconds 300 --out data/room
uv run python -m train.distill  --data data/room --epochs 30
uv run python -m train.eval     --data data/room --ckpt checkpoints/student.pt
```
