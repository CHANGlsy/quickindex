# -*- coding: utf-8 -*-
"""QGIS 层自测：真的把插件装进一个 QgsApplication 里跑一遍。

用 QGIS 自带的 python 运行（不用开 QGIS 界面）：
    set QT_QPA_PLATFORM=offscreen
    D:\\bin\\python-qgis-ltr.bat plugins\\quickindex\\tests\\test_qgis.py

做的事：
  * 插件能被 classFactory 造出来、initGui 不炸、provider 注册进 processingRegistry
  * 三个算法通过 processing.run 真跑：指数、PCA、VRT
  * 输出图层能被 QgsRasterLayer 打开、统计量对得上、能套上色带
  * unload 之后 provider 干净地消失
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)
PLUGINS_ROOT = os.path.dirname(PLUGIN_DIR)
OUT = os.path.join(HERE, "_out")
os.makedirs(OUT, exist_ok=True)

# 把 "用户目录" 指向工作区：Processing 会往 %APPDATA%\python 里写脚本目录，
# 这里换个位置，测试就不污染真正的 QGIS 配置
_FAKE_HOME = os.path.join(OUT, "_home")
os.makedirs(_FAKE_HOME, exist_ok=True)
os.environ["APPDATA"] = _FAKE_HOME
os.environ["HOME"] = _FAKE_HOME
os.environ["USERPROFILE"] = _FAKE_HOME

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, PLUGINS_ROOT)
sys.path.insert(0, PLUGIN_DIR)

# QGIS 自带的 processing 插件不在默认 sys.path 里，手动加一下
_QP = os.path.join(os.environ.get("QGIS_PREFIX_PATH", ""), "python", "plugins")
if os.path.isdir(_QP) and _QP not in sys.path:
    sys.path.append(_QP)

import numpy as np  # noqa: E402
from osgeo import gdal  # noqa: E402

from qgis.core import (  # noqa: E402
    Qgis,
    QgsApplication,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsRasterLayer,
    QgsSingleBandPseudoColorRenderer,
)

gdal.UseExceptions()

FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"  [ok]   {name}")
    else:
        print(f"  [FAIL] {name}  {detail}")
        FAILED.append(name)


def read_tif(path, band=1):
    """注意：gdal.Open(...) 的临时对象会先被回收，必须先拿住 dataset。"""
    ds = gdal.Open(path)
    arr = ds.GetRasterBand(band).ReadAsArray()
    desc = ds.GetRasterBand(band).GetDescription() or ""
    ds = None
    return arr, desc


# ------------------------------------------------------------------ 桩 iface

class _Bar:
    def __init__(self):
        self.messages = []

    def pushInfo(self, title, text=""):        # noqa: N802
        self.messages.append(("info", title, text))

    def pushWarning(self, title, text=""):     # noqa: N802
        self.messages.append(("warn", title, text))

    def pushCritical(self, title, text=""):    # noqa: N802
        self.messages.append(("crit", title, text))

    def pushSuccess(self, title, text=""):     # noqa: N802
        self.messages.append(("ok", title, text))


class _Canvas:
    def __init__(self):
        self.refreshed = 0

    def refresh(self):
        self.refreshed += 1


class _Iface:
    """只实现插件实际用到的那几个方法。"""

    def __init__(self):
        self.bar = _Bar()
        self.canvas = _Canvas()
        self.toolbars = []
        self.menu_actions = []
        self.active = None
        self._window = None

    def addToolBar(self, name):            # noqa: N802
        from qgis.PyQt.QtWidgets import QToolBar
        tb = QToolBar(name)
        self.toolbars.append(tb)
        return tb

    def addPluginToMenu(self, name, action):       # noqa: N802
        self.menu_actions.append(action)

    def removePluginMenu(self, name, action):      # noqa: N802
        if action in self.menu_actions:
            self.menu_actions.remove(action)

    def mainWindow(self):                  # noqa: N802
        if self._window is None:
            from qgis.PyQt.QtWidgets import QMainWindow
            self._window = QMainWindow()
        return self._window

    def messageBar(self):                  # noqa: N802
        return self.bar

    def mapCanvas(self):                   # noqa: N802
        return self.canvas

    def activeLayer(self):                 # noqa: N802
        return self.active


# ------------------------------------------------------------------ 测试数据

# 顺手拿个国内常用坐标系来测：CGCS2000 3 度带
WKT = (
    'PROJCS["CGCS2000 / 3-degree Gauss-Kruger CM 105E",'
    'GEOGCS["China Geodetic Coordinate System 2000",DATUM["China_2000",'
    'SPHEROID["CGCS2000",6378137,298.257222101]],PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",105],'
    'PARAMETER["scale_factor",1],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",0],UNIT["metre",1]]'
)


def write_stack(path, rows=30, cols=24, bands=5, nodata=None):
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    base = 500.0 + 30.0 * xx + 20.0 * yy
    arr = np.stack([
        base * 0.45 + rng.normal(0, 2, (rows, cols)),   # green
        base * 0.30 + rng.normal(0, 2, (rows, cols)),   # blue
        base * 0.40 + rng.normal(0, 2, (rows, cols)),   # red
        base * 1.20 + rng.normal(0, 2, (rows, cols)),   # nir
        base * 0.70 + rng.normal(0, 2, (rows, cols)),   # swir
    ][:bands])
    ds = gdal.GetDriverByName("GTiff").Create(
        path, cols, rows, arr.shape[0], gdal.GDT_Float32)
    ds.SetGeoTransform((500000.0, 30.0, 0.0, 4000000.0, 0.0, -30.0))
    ds.SetProjection(WKT)
    for i in range(arr.shape[0]):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(arr[i].astype(np.float32))
        if nodata is not None:
            b.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None
    return arr


def main():
    app = QgsApplication([], True)
    app.initQgis()
    print("QGIS", Qgis.QGIS_VERSION)

    # processing.run 要求 Processing 插件先初始化
    from processing.core.Processing import Processing
    Processing.initialize()

    from qgis import processing
    from qgis.PyQt.QtWidgets import QToolButton

    print("\n插件加载")
    import quickindex
    iface = _Iface()
    plugin = quickindex.classFactory(iface)
    check("classFactory 返回插件对象", plugin is not None)
    plugin.initGui()
    check("工具栏建起来了", len(iface.toolbars) == 1)
    check("工具栏里有一个带菜单的按钮",
          any(isinstance(w, QToolButton) for w in iface.toolbars[0].findChildren(QToolButton)))
    check("菜单挂了 5 个动作", len(iface.menu_actions) == 5,
          str([a.text() for a in iface.menu_actions]))
    check("provider 注册成功",
          QgsApplication.processingRegistry().providerById("quickindex") is not None)
    ids = [a.id() for a in
           QgsApplication.processingRegistry().providerById("quickindex").algorithms()
           if not a.id().endswith(":__init__")]
    check("三个算法都在", all(f"quickindex:{n}" in ids for n in ("index", "pca", "vrt")),
          str(ids))

    tif = os.path.join(OUT, "q_test_stack.tif")
    stack = write_stack(tif)

    print("\n指数算法（processing.run）")
    out_ndvi = os.path.join(OUT, "q_test_ndvi.tif")
    feedback = QgsProcessingFeedback()
    res = processing.run("quickindex:index", {
        "INPUT": tif,
        "INDEX": 0,
        "NIR_BAND": 4, "RED_BAND": 3, "GREEN_BAND": 1, "BLUE_BAND": 2, "SWIR_BAND": 5,
        "CLAMP": True,
        "OUTPUT": out_ndvi,
    }, feedback=feedback)
    expect = (stack[3] - stack[2]) / (stack[3] + stack[2])
    check("输出文件存在", os.path.exists(out_ndvi))
    layer = QgsRasterLayer(out_ndvi, "ndvi", "gdal")
    check("能被 QgsRasterLayer 打开", layer.isValid())
    vals, _desc = read_tif(out_ndvi)
    expect = (stack[3] - stack[2]) / (stack[3] + stack[2])
    check("算法结果与手算一致",
          np.allclose(vals, expect.astype(np.float32), atol=2e-3),
          f"maxdiff={np.abs(vals - expect).max():.4f}")
    check("返回了均值统计", "MEAN" in res and abs(res["MEAN"] - float(expect.mean())) < 1e-3,
          str(res.get("MEAN")))

    print("\nPCA 算法")
    out_pca = os.path.join(OUT, "q_test_pca.tif")
    res2 = processing.run("quickindex:pca", {
        "INPUT_RASTERS": [tif],
        "MAX_SAMPLE": 0,
        "NCOMP": 3,
        "OUTPUT": out_pca,
    }, feedback=feedback)
    layer_pca = QgsRasterLayer(out_pca, "pca", "gdal")
    check("PCA 输出 3 个波段", layer_pca.bandCount() == 3, str(layer_pca.bandCount()))
    check("PC1 贡献率通过输出参数返回", 0.0 < res2["PC1_PCT"] <= 100.0,
          str(res2.get("PC1_PCT")))
    _pc1, pc1_desc = read_tif(out_pca, 1)
    check("PC 波段描述带贡献率", "%" in pc1_desc, pc1_desc)

    print("\nVRT 算法")
    out_vrt = os.path.join(OUT, "q_test_merged.vrt")
    single = []
    for i in range(3):
        p = os.path.join(OUT, f"q_test_b{i + 1}.tif")
        ds = gdal.GetDriverByName("GTiff").Create(p, 24, 30, 1, gdal.GDT_Float32)
        ds.SetGeoTransform((500000.0, 30.0, 0.0, 4000000.0, 0.0, -30.0))
        ds.SetProjection(WKT)
        ds.GetRasterBand(1).WriteArray(stack[i].astype(np.float32))
        ds.FlushCache()
        ds = None
        single.append(p)
    processing.run("quickindex:vrt", {
        "INPUT_RASTERS": single,
        "OUTPUT": out_vrt,
    }, feedback=feedback)
    check("VRT 生成且波段数正确",
          os.path.exists(out_vrt) and QgsRasterLayer(out_vrt, "v", "gdal").bandCount() == 3)
    check("VRT 挂上投影", bool(QgsRasterLayer(out_vrt, "v", "gdal").crs().isValid()))

    print("\n自动配色")
    from quickindex import render
    ok = render.apply_style(layer, "index")
    check("指数图层换成伪彩色渲染器", ok and isinstance(
        layer.renderer(), QgsSingleBandPseudoColorRenderer))
    check("色带着色器已设置", layer.renderer().shader() is not None)
    ok = render.apply_style(layer_pca, "pca")
    check("PCA 图层换成灰度渲染器", ok and layer_pca.renderer().type() == "singlebandgray",
          layer_pca.renderer().type())

    print("\n算法加载后自动配色（postProcessor 钩子）")
    from quickindex import algorithms as algs
    ctx = QgsProcessingContext()
    details = ctx.layerToLoadOnCompletionDetails(out_ndvi)
    pp = algs._StyleAfterLoad("index")
    details.setPostProcessor(pp)
    check("postProcessor 已挂到加载详情", details.postProcessor() is pp)
    layer2 = QgsRasterLayer(out_ndvi, "ndvi2", "gdal")
    pp.postProcessLayer(layer2, ctx, QgsProcessingFeedback())
    check("钩子触发后图层变成伪彩色",
          isinstance(layer2.renderer(), QgsSingleBandPseudoColorRenderer))

    print("\n活动图层上色入口")
    iface.active = layer
    render.style_active_layer(iface)
    check("没有图层时提示 / 有图层时成功",
          any(m[0] in ("ok", "warn") for m in iface.bar.messages), str(iface.bar.messages[-1:]))

    print("\n卸载")
    plugin.unload()
    check("provider 已注销",
          QgsApplication.processingRegistry().providerById("quickindex") is None)
    check("菜单动作清空", len(iface.menu_actions) == 0, str(len(iface.menu_actions)))

    print()
    if FAILED:
        print(f"❌ {len(FAILED)} 项失败：{FAILED}")
        code = 1
    else:
        print("✅ 全部通过")
        code = 0

    # offscreen 模式 + 关掉 QgsApplication，Qt 销毁顺序偶发访问违例；
    # 那是无头环境的毛病，不是插件的问题，所以刷完输出直接硬退。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
