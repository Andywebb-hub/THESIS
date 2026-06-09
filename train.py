import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')  # 修复GUI报错
import matplotlib.pyplot as plt
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

# ===================== 配置 =====================
EXCEL_FILE = "christophe (1).xlsx"
CONFIDENCE_LEVEL = 0.95


# =================================================

def load_data(excel_path):
    df = pd.read_excel(excel_path)

    def to_num(arr):
        return pd.to_numeric(arr, errors='coerce')

    years = to_num(df.iloc[3, 6:33].values)
    c1 = to_num(df.iloc[4, 6:33].values)
    c2 = to_num(df.iloc[5, 6:33].values)
    c3 = to_num(df.iloc[6, 6:33].values)

    mask = ~(np.isnan(years) | np.isnan(c1) | np.isnan(c2) | np.isnan(c3))
    return years[mask].astype(int), c1[mask], c2[mask], c3[mask]


def ci_calc(samples, conf=0.95):
    n = len(samples)
    m = np.mean(samples)
    se = stats.sem(samples)
    t = stats.t.ppf((1 + conf) / 2, n - 1)
    me = t * se
    return m, m - me, m + me


def compute_all(years, c1, c2, c3, conf=0.95):
    res = []
    for y, a, b, c in zip(years, c1, c2, c3):
        mean, lo, hi = ci_calc([a, b, c], conf)
        res.append([y, a, b, c, mean, lo, hi])
    return pd.DataFrame(res, columns=['year', 'c1', 'c2', 'c3', 'mean', 'lo', 'hi'])


def plot_result(df):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.figure(figsize=(16, 10))

    plt.plot(df.year, df.c1, 'o-', lw=2.5, color='#2E86AB', label='Нагрузка 1 (МВт)')
    plt.plot(df.year, df.c2, 's-', lw=2.5, color='#A23B72', label='Нагрузка 2 (МВт)')
    plt.plot(df.year, df.c3, '^-', lw=2.5, color='#F18F01', label='Нагрузка 3 (МВт)')
    plt.plot(df.year, df['mean'], 'D--', lw=3.5, color='#C73E1D', label='Среднее')
    plt.fill_between(df.year, df.lo, df.hi, color='#C73E1D', alpha=0.3, label='95% Дов. интервал')

    plt.xlabel('Годы', fontsize=16, fontweight='bold')
    plt.ylabel('Нагрузка (МВт)', fontsize=16, fontweight='bold')
    plt.title('Динамика нагрузки 2024–2050 с доверительным интервалом', fontsize=18, fontweight='bold')
    plt.xticks(df.year[::2], rotation=45)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=12)
    plt.ylim(bottom=0)
    plt.tight_layout()
    plt.savefig('нагрузка_доверительный_интервал.png', dpi=300)
    plt.close()


# ===================== 主程序 =====================
if name == "main":
    years, c1, c2, c3 = load_data(EXCEL_FILE)
    df = compute_all(years, c1, c2, c3, CONFIDENCE_LEVEL)

    print("=== 计算结果（前10行）===")
    print(df.round(2).head(10))

    plot_result(df)
    df.to_excel("результаты_доверительного_интервала.xlsx", index=False)

    print("\n✅ 运行成功！")
    print("📊 图片已保存：нагрузка_доверительный_интервал.png")
    print("📄 Excel已保存：результаты_доверительного_интервала.xlsx")