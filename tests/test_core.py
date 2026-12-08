# -*- coding: utf-8 -*-
"""core.py 的自测：不依赖 QGIS，只需要 numpy + GDAL。

用法（Windows，用 QGIS 自带的 python）：
    D:\\bin\\python-qgis-ltr.bat tests\\test_core.py
或者任何装了 numpy 与 gdal 的 python：
    python tests/test_core.py

覆盖点：
  * NDVI 数值与手算一致
  * 分块边界（block 故意设小）不产生接缝
  * nodata / 分母为 0 → -9999，且不进统计
  * 指数选择（NDWI/NDBI/SAVI/EVI）公式正确
  * PCA 特征值降序、贡献率合计 100、投影可还原
  * PCA 抽样后结果仍接近全量
  * VRT 合波段
"""

import os
import sys
import tempfile

import numpy as np
from osgeo import gdal

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

gdal.UseExceptions()

# 产物落在 tests/_out 里，跑完可以直接拿这些文件去 QGIS 里看
_PLUGIN_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.join(_PLUGIN_DIR, "tests", "_out")
os.makedirs(TMP, exist_ok=True)
FAILED = []


def check(name, cond, detail=""):
    if cond:
        print(f"  [ok]   {name}")
    else:
        print(f"  [FAIL] {name}  {detail}")
        FAILED.append(name)


def write_tif(path, array3d, nodata=None, gt=(100.0, 30.0, 0.0, 5000000.0, 0.0, -30.0)):
    bands, rows, cols = array3d.shape
    ds = gdal.GetDriverByName("GTiff").Create(
        path, cols, rows, bands, gdal.GDT_Float32)
    ds.SetGeoTransform(gt)
    ds.SetProjection('GEOGCS["WGS 84",DATUM["WGS_1984",'
                     'SPHEROID["WGS 84",6378137,298.257223563]],'
                     'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')
    for i in range(bands):
        band = ds.GetRasterBand(i + 1)
        band.WriteArray(array3d[i].astype(np.float32))
        if nodata is not None:
            band.SetNoDataValue(nodata)
    ds.FlushCache()
    ds = None


def read_band(path, band=1):
    ds = gdal.Open(path)
    arr = ds.GetRasterBand(band).ReadAsArray()
    ds = None
    return arr


def band_count(path):
    ds = gdal.Open(path)
    n = ds.RasterCount
    ds = None
    return n


def band_desc(path, band=1):
    ds = gdal.Open(path)
    desc = ds.GetRasterBand(band).GetDescription() or ""
    ds = None
    return desc


def ds_metadata(path):
    ds = gdal.Open(path)
    md = dict(ds.GetMetadata() or {})
    ds = None
    return md


def make_stack(rows=53, cols=37, seed=7):
    """绿/蓝/红/近红外/短波红外 五个波段，有梯度也有噪声。"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    base = 800.0 + 20.0 * xx + 15.0 * yy
    green = base * 0.45 + rng.normal(0, 3, (rows, cols))
    blue = base * 0.35 + rng.normal(0, 3, (rows, cols))
    red = base * 0.40 + rng.normal(0, 3, (rows, cols))
    nir = base * 1.10 + rng.normal(0, 3, (rows, cols))
    swir = base * 0.75 + rng.normal(0, 3, (rows, cols))
    return np.stack([green, blue, red, nir, swir])


# ------------------------------------------------------------------ 指数

def test_index_values():
    print("NDVI 数值")
    stack = make_stack()
    tif = os.path.join(TMP, "stack.tif")
    write_tif(tif, stack)
    out = os.path.join(TMP, "ndvi.tif")

    stats = core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", out, block=8)

    red, nir = stack[2], stack[3]
    expect = (nir - red) / (nir + red)
    got = read_band(out)
    check("输出形状一致", got.shape == red.shape, f"{got.shape} vs {red.shape}")
    check("NDVI 与手算一致（分块 8 行）",
          np.allclose(got, expect.astype(np.float32), atol=1e-6),
          f"maxdiff={np.abs(got - expect.astype(np.float32)).max():.3e}")
    check("统计量均值对得上", abs(stats["mean"] - expect.mean()) < 1e-5,
          f"{stats['mean']:.6f} vs {expect.mean():.6f}")
    check("均值在 0~1 之间（植被像元）", 0.0 < stats["mean"] < 1.0,
          str(stats["mean"]))
    check("输出带波段描述", "NDVI" in band_desc(out))
    check("元数据写了公式", "QUICKINDEX_FORMULA" in ds_metadata(out))
    return tif


def test_block_seams(tif):
    print("分块边界")
    a = os.path.join(TMP, "ndvi_block1.tif")
    b = os.path.join(TMP, "ndvi_block64.tif")
    core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", a, block=1)
    core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", b, block=64)
    check("block=1 与 block=整图 结果完全一致",
          np.array_equal(read_band(a), read_band(b)))


def test_nodata_and_division():
    print("nodata 与除零")
    rows, cols = 16, 16
    red = np.full((rows, cols), 1000.0)
    nir = np.full((rows, cols), 3000.0)
    red[0:2, :] = -9999.0        # 明确 nodata
    nir[2:4, :] = 0.0            # 分母为 0 的情形
    red[2:4, :] = 0.0
    tif = os.path.join(TMP, "holes.tif")
    write_tif(tif, np.stack([nir, red]), nodata=-9999.0)
    out = os.path.join(TMP, "holes_ndvi.tif")

    stats = core.run_index(tif, {"NIR": 1, "RED": 2}, "ndvi", out)
    got = read_band(out)
    check("nodata 像元写成 -9999", np.all(got[0:2, :] == -9999.0))
    check("分母为 0 写成 -9999", np.all(got[2:4, :] == -9999.0))
    check("有效像元仍是 0.5", np.allclose(got[4:, :], 0.5))
    check("有效像元数正确", stats["valid_pixels"] == rows * cols - 4 * cols,
          str(stats["valid_pixels"]))
    check("-9999 没污染最小值", stats["min"] >= 0.0, str(stats["min"]))


def test_other_indices():
    print("其它指数公式")
    stack = make_stack(rows=24, cols=24)
    tif = os.path.join(TMP, "stack2.tif")
    write_tif(tif, stack)
    green, blue, red, nir, swir = stack

    cases = {
        "ndwi": ({"GREEN": 1, "NIR": 4}, (green - nir) / (green + nir)),
        "ndbi": ({"SWIR": 5, "NIR": 4}, (swir - nir) / (swir + nir)),
        "savi": ({"NIR": 4, "RED": 3}, 1.5 * (nir - red) / (nir + red + 0.5)),
        "evi": ({"NIR": 4, "RED": 3, "BLUE": 2},
                2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)),
    }
    for kind, (bands, expect) in cases.items():
        out = os.path.join(TMP, f"{kind}.tif")
        core.run_index(tif, bands, kind, out, clamp=None)
        got = read_band(out)
        check(f"{kind} 公式正确",
              np.allclose(got, expect.astype(np.float32), atol=1e-5),
              f"maxdiff={np.abs(got - expect.astype(np.float32)).max():.3e}")


def test_clamp_and_errors():
    print("截断与报错")
    tif = os.path.join(TMP, "stack.tif")
    out = os.path.join(TMP, "ndvi_clamped.tif")
    core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", out, clamp=(-1.0, 1.0))
    got = read_band(out)
    check("截断后不超过 1", got.max() <= 1.0 + 1e-6)

    for kwargs, tag in [
        ({"band_index": {"NIR": 99, "RED": 3}}, "波段号越界"),
        ({"band_index": {"NIR": 4}}, "缺波段"),
    ]:
        try:
            core.run_index(tif, kwargs["band_index"], "ndvi",
                           os.path.join(TMP, "x.tif"))
            check(f"{tag} 应该报错", False)
        except core.QuickIndexError:
            check(f"{tag} 报出可读错误", True)


def test_envi_output():
    print("ENVI 输出")
    tif = os.path.join(TMP, "stack.tif")
    out = os.path.join(TMP, "ndvi_envi.dat")
    core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", out)
    hdr = os.path.splitext(out)[0] + ".hdr"
    check("生成 .dat 与 .hdr", os.path.exists(out) and os.path.exists(hdr), hdr)
    ds = gdal.Open(out)
    check("ENVI 可被 GDAL 读回", ds is not None and ds.RasterCount == 1)
    ds = None
    core.run_index(tif, {"NIR": 4, "RED": 3}, "ndvi", os.path.join(TMP, "ndvi_envi.dat"))


# ------------------------------------------------------------------ PCA

def test_pca():
    print("PCA")
    rng = np.random.default_rng(11)
    rows, cols = 40, 30
    # 三个波段：共同的"照度"因子 + 各自独立噪声 → PC1 应几乎平行于全 1 向量
    common = rng.normal(0, 10, (rows, cols))
    b1 = common + rng.normal(0, 1.0, (rows, cols))
    b2 = common + rng.normal(0, 1.0, (rows, cols))
    b3 = common + rng.normal(0, 1.0, (rows, cols))
    tif = os.path.join(TMP, "pca_in.tif")
    write_tif(tif, np.stack([b1, b2, b3]))
    out = os.path.join(TMP, "pca_out.tif")

    res = core.run_pca([(tif, 1), (tif, 2), (tif, 3)], out, max_sample=0, block=7)

    check("输出 3 个波段", band_count(out) == 3)
    check("特征值降序", all(res["eigenvalues"][i] >= res["eigenvalues"][i + 1]
                          for i in range(2)), str(res["eigenvalues"]))
    check("贡献率合计 100%", abs(sum(res["ratios"]) - 100.0) < 1e-6,
          str(sum(res["ratios"])))
    check("PC1 贡献率 > 90%（强相关数据）", res["ratios"][0] > 90.0,
          f"{res['ratios'][0]:.2f}%")
    check("累计贡献率单调", all(res["cumulative"][i] <= res["cumulative"][i + 1]
                            for i in range(2)))
    check("日志报告有表格", "PC1" in core.pca_report(res) and "贡献率" in core.pca_report(res))

    # 还原检查：x = mean + pc @ vecs，用第一主成分的投影反算
    src = np.stack([b1, b2, b3]).reshape(3, -1).T
    pcs = np.stack([read_band(out, i + 1).ravel() for i in range(3)])
    mean = np.array(res["mean"])
    recon = mean + pcs.T @ np.linalg.pinv(np.eye(3))  # 占位，下面用完整投影校验
    del recon

    centred = src - mean
    cov = np.cov(centred, rowvar=False, bias=True)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    vecs = eigvecs[:, order]
    proj = centred @ vecs
    check("投影结果与 numpy 独立实现一致（符号可相反）",
          np.allclose(np.abs(pcs.T), np.abs(proj), atol=1e-3),
          f"maxdiff={np.abs(np.abs(pcs.T) - np.abs(proj)).max():.4f}")
    check("PC1 与全 1 向量几乎同向（>0.95）",
          abs(abs(np.dot(vecs[:, 0], np.ones(3) / np.sqrt(3)))) > 0.95,
          str(vecs[:, 0]))
    return tif


def test_pca_multi_file_and_sampling():
    print("PCA 多文件 + 抽样")
    rng = np.random.default_rng(3)
    rows, cols = 60, 60
    common = rng.normal(0, 5, (rows, cols))
    paths = []
    for i in range(3):
        arr = common + rng.normal(0, 2.0, (rows, cols))
        p = os.path.join(TMP, f"pca_b{i + 1}.tif")
        write_tif(p, np.stack([arr]))
        paths.append(p)

    full = core.run_pca([(p, 1) for p in paths],
                        os.path.join(TMP, "pca_full.tif"), max_sample=0)
    sampled = core.run_pca([(p, 1) for p in paths],
                           os.path.join(TMP, "pca_samp.tif"), max_sample=500)
    check("多文件输入能跑通", full["components"] == 3)
    check("抽样确实生效", sampled["stride"] > 1, str(sampled["stride"]))
    check("抽样后贡献率接近全量",
          abs(full["ratios"][0] - sampled["ratios"][0]) < 2.0,
          f"{full['ratios'][0]:.2f} vs {sampled['ratios'][0]:.2f}")
    check("抽样像元数不超过上限一倍",
          sampled["samples"] <= 2 * 500, str(sampled["samples"]))

    out = core.run_pca([(paths[0], 1), (paths[1], 1), (paths[2], 1)],
                       os.path.join(TMP, "pca_2pc.tif"), ncomp=2)
    check("ncomp=2 只输出 2 个波段", band_count(os.path.join(TMP, "pca_2pc.tif")) == 2)
    check("ncomp 不改变贡献率", abs(out["ratios"][0] - full["ratios"][0]) < 1e-9)

    # 尺寸不一致应当报错
    small = os.path.join(TMP, "small.tif")
    write_tif(small, np.stack([np.zeros((10, 10))]))
    try:
        core.run_pca([(paths[0], 1), (small, 1)], os.path.join(TMP, "bad.tif"))
        check("尺寸不一致应报错", False)
    except core.QuickIndexError as exc:
        check("尺寸不一致给出可读提示", "尺寸" in str(exc), str(exc))


def test_pca_nodata():
    print("PCA 忽略 nodata")
    rows, cols = 20, 20
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float64)
    a = 100.0 + 2.0 * xx
    b = 200.0 + xx - 1.5 * yy
    a[0:5, :] = -9999
    p = os.path.join(TMP, "pca_holes.tif")
    write_tif(p, np.stack([a, b]), nodata=-9999)
    out = os.path.join(TMP, "pca_holes_out.tif")
    res = core.run_pca([(p, 1), (p, 2)], out, max_sample=0)
    got = read_band(out)
    check("PC1 的 nodata 区也是 -9999", np.all(got[0:5, :] == -9999.0))
    check("均值没被 -9999 污染（应在几十到几百量级）",
          abs(res["mean"][0] - 119.0) < 20 and abs(res["mean"][1] - 185.0) < 20,
          str(res["mean"]))
    check("贡献率合计 100%", abs(sum(res["ratios"]) - 100.0) < 1e-6)


# ------------------------------------------------------------------ VRT

def test_vrt():
    print("VRT 合波段")
    stack = make_stack(rows=12, cols=10)
    paths = []
    for i in range(stack.shape[0]):
        p = os.path.join(TMP, f"band_{i + 1}.tif")
        write_tif(p, np.stack([stack[i]]))
        paths.append(p)
    vrt = os.path.join(TMP, "merged.vrt")
    core.build_vrt(paths, vrt)
    ds = gdal.Open(vrt)
    check("VRT 波段数 = 文件数", ds.RasterCount == len(paths), str(ds.RasterCount))
    check("VRT 数据等于原文件", np.allclose(ds.GetRasterBand(4).ReadAsArray(), stack[3]))
    ds = None
    check("VRT 只是个索引文件（小于 200KB）",
          os.path.getsize(vrt) < 200 * 1024, str(os.path.getsize(vrt)))


def main():
    print(f"临时目录：{TMP}\n")
    tif = test_index_values()
    test_block_seams(tif)
    test_nodata_and_division()
    test_other_indices()
    test_clamp_and_errors()
    test_envi_output()
    test_pca()
    test_pca_multi_file_and_sampling()
    test_pca_nodata()
    test_vrt()

    print()
    if FAILED:
        print(f"❌ {len(FAILED)} 项失败：{FAILED}")
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
