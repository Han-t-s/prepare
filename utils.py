import numpy as np
from scipy import stats

def cs_feat_stat(data, plot=True):
    """
    针对 (Days, Minutes, Stocks) 数据进行截面统计后再取时间平均
    """
    # 1. Reshape 到 (Time_steps, Stocks)
    # 无论输入是 (D, M, S) 还是已合并的 (T, S)，都统一转为 2D
    print(f"--- [Input Shape: {data.shape}] ---")
    n_stocks = data.shape[-1]
    v_2d = data.reshape(-1, n_stocks)
    total_time_steps = v_2d.shape[0]

    # 2. 计算每一行的 NaN 和 Zero 比例
    # nan_mask: True 代表是空值
    nan_mask = np.isnan(v_2d)
    zero_mask = (v_2d == 0)

    # 每个时间步的比例
    nan_ratios = np.mean(nan_mask, axis=1)
    zero_ratios = np.mean(zero_mask, axis=1)

    # 3. 截面统计计算（忽略 NaN）
    # 使用 np.nan* 系列函数可以自动跳过空值进行向量化计算
    with np.errstate(all='ignore'):  # 忽略全空行导致的警告
        means = np.nanmean(v_2d, axis=1)
        stds = np.nanstd(v_2d, axis=1)
        maxs = np.nanmax(v_2d, axis=1)
        mins = np.nanmin(v_2d, axis=1)

        # 分位数计算 (axis=1)
        qs = np.nanpercentile(v_2d, [25, 50, 75], axis=1)
        q25s, q50s, q75s = qs[0], qs[1], qs[2]

        # 偏度和峰度 (scipy stats 支持 axis)
        # nan_policy='omit' 会忽略每行中的 NaN
        skews = stats.skew(v_2d, axis=1, nan_policy='omit')
        kurts = stats.kurtosis(v_2d, axis=1, nan_policy='omit')

    # 4. 对所有时间步取平均 (Time-series Average)
    # 注意: 如果某个时间步全为 NaN, 该步的结果为 NaN, 取平均时应再次忽略
    res = {
        "Mean": np.nanmean(means),
        "Std": np.nanmean(stds),
        "Max": np.nanmean(maxs),
        "Min": np.nanmean(mins),
        "Q1": np.nanmean(q25s),
        "Median": np.nanmean(q50s),
        "Q3": np.nanmean(q75s),
        "Skew": np.nanmean(skews),
        "Kurt": np.nanmean(kurts),
        "NaN_Ratio": np.nanmean(nan_ratios),
        "Zero_Ratio": np.nanmean(zero_ratios)
    }

    # 5. 打印结果
    print(f"--- Cross-Sectional Average Statistics ---")
    print(f"Avg NaN Ratio: {res['NaN_Ratio']:.2%} | Avg Zero Ratio: {res['Zero_Ratio']:.2%}")
    print(f"Avg Skew: {res['Skew']:.4f} | Avg Kurt: {res['Kurt']:.4f}")
    print(f"Avg Mean: {res['Mean']:.4e} | Avg Std: {res['Std']:.4e}")
    print(f"Avg Min: {res['Min']:.4f} | Avg Q1: {res['Q1']:.4f} | Avg Median: {res['Median']:.4f} | Avg Q3: {res['Q3']:.4f} | Avg Max: {res['Max']:.4f}")

    if plot:
        plot_distribution(data, sample_size=1000000)

    return res


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_distribution(data, sample_size=1000000):
    # 1. 展平并采样（去除 NaN）
    flat_data = data.ravel()
    flat_data = flat_data[~np.isnan(flat_data)]

    if len(flat_data) > sample_size:
        sampled_data = np.random.choice(flat_data, size=sample_size, replace=False)
    else:
        sampled_data = flat_data

    # 创建画布
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    plt.subplots_adjust(hspace=0.3, wspace=0.2)

    # --- 图 1: 原始分布（全量程） ---
    sns.histplot(sampled_data, bins=100, kde=True, ax=axes[0, 0], color='skyblue')
    axes[0, 0].set_title('Global Distribution (Original Scale)')
    axes[0, 0].set_xlabel('Value')

    # --- 图 2: 主体分布（限制分位数，排除极端离群值影响） ---
    # 限制在 [1%, 99%] 分位数之间，能看清 98% 的数据形态
    lower, upper = np.percentile(sampled_data, [1, 99])
    sns.histplot(sampled_data[(sampled_data >= lower) & (sampled_data <= upper)],
                 bins=100, kde=True, ax=axes[0, 1], color='salmon')
    axes[0, 1].set_title(f'Main Bulk (1st to 99th Percentile: {lower:.1f} to {upper:.1f})')
    axes[0, 1].set_xlabel('Value')

    # --- 图 3: 对数纵轴分布（查看长尾细节） ---
    sns.histplot(sampled_data, bins=100, ax=axes[1, 0], color='green', log_scale=(False, True))
    axes[1, 0].set_title('Distribution with Log Y-axis (Better for Heavy Tails)')
    axes[1, 0].set_xlabel('Value')
    axes[1, 0].set_ylabel('Log Frequency')

    # --- 图 4: 箱线图（Box Plot） ---
    sns.boxplot(x=sampled_data, ax=axes[1, 1], color='gold', fliersize=1)
    axes[1, 1].set_title('Box Plot (Outliers Visualization)')
    axes[1, 1].set_xlabel('Value')

    print(f"Plot Sample size: {len(sampled_data)}")


import numpy as np
import pandas as pd

def safe_div(a, b):
    """
    稳健的除法函数：当分母为 0 时返回 NaN。
    支持标量及 NumPy 数组运算。
    """
    # 将输入转换为 numpy 对象，确保兼容性
    a = np.asanyarray(a)
    b = np.asanyarray(b)
    
    # 1. 创建一个全为 NaN 的结果数组，指定为 float 类型（因为 NaN 是浮点数）
    # 2. 仅在 b != 0 的索引位置执行除法
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b != 0)


def bfill_minute(data):
    """
    针对（天，分钟，股票）维度数据，在分钟维度(axis=1)进行向后填充。
    """
    # 1. 记录原始形状 (419, 241, 274)
    n_days, n_mins, n_stocks = data.shape

    # 2. 转置并将“分钟”轴放在第一维，以便后续处理
    # 形状变为 (241, 419, 274)
    data_transposed = data.transpose(1, 0, 2)

    # 3. 将 (419, 274) 压平，变成 (241, 419 * 274)
    # 这样每一列就是一个完整的“某天某只股票”的分钟序列
    flattened_data = data_transposed.reshape(n_mins, -1)

    # 4. 使用 Pandas 的 bfill 进行向后填充（沿分钟方向轴 0）
    # 分钟维度的开头 NaN 会被后面第一个出现的非 NaN 值填充
    df_filled = pd.DataFrame(flattened_data).bfill().values

    # 5. 还原形状并转回原始轴序
    # (241, 419 * 274) -> (241, 419, 274) -> (419, 241, 274)
    result = df_filled.reshape(n_mins, n_days, n_stocks).transpose(1, 0, 2)

    return result

import numpy as np

def neutra(data1, data2):
    """
    对 data1 进行针对 data2 的中性化（含截距项）
    形状均为 (days, minutes, stocks)
    """
    # 1. 为了处理截距项，我们需要计算横截面均值
    # 沿着 stocks 维度（axis=2）计算
    y_mean = np.nanmean(data1, axis=2, keepdims=True)
    x_mean = np.nanmean(data2, axis=2, keepdims=True)

    # 2. 中心化数据（去均值）
    y_centered = data1 - y_mean
    x_centered = data2 - x_mean

    # 3. 计算回归系数 beta = Cov(x, y) / Var(x)
    # 分子: sum((x - x_mean) * (y - y_mean))
    numerator = np.nansum(x_centered * y_centered, axis=2, keepdims=True)
    # 分母: sum((x - x_mean)^2)
    denominator = np.nansum(x_centered**2, axis=2, keepdims=True)

    # 计算 beta，处理分母为 0 的情况
    beta = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)

    # 4. 计算残差（Residuals）
    # 这里的 alpha 已经自动包含在去均值的逻辑里了
    # 最终结果 epsilon = (y - y_mean) - beta * (x - x_mean)
    neutralized_data = y_centered - beta * x_centered

    return neutralized_data

import numpy as np

def corr(data1, data2):
    """
    计算两个 label 之间的最终平均相关系数
    输入形状：(days, minutes, stocks)
    """
    # --- 1. 计算截面相关性 (Cross-sectional Correlation) ---
    # 计算每一时间点所有股票的均值
    mu1 = np.nanmean(data1, axis=2, keepdims=True)
    mu2 = np.nanmean(data2, axis=2, keepdims=True)

    # 中心化（去均值）
    d1 = data1 - mu1
    d2 = data2 - mu2

    # 计算分子：sum((x-mux)*(y-muy))
    numerator = np.nansum(d1 * d2, axis=2)

    # 计算分母：sqrt(sum((x-mux)^2) * sum((y-muy)^2))
    denom1 = np.nansum(d1**2, axis=2)
    denom2 = np.nansum(d2**2, axis=2)
    denominator = np.sqrt(denom1 * denom2)

    # 得到 corr_matrix，形状为 (days, minutes)
    # 使用 np.divide 防止除 0
    corr_matrix = np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan),
        where=denominator != 0
    )

    # --- 2. 层次平均 ---
    # a. 先对每一天内的所有分钟求平均，得到 (days,)
    daily_avg_corr = np.nanmean(corr_matrix, axis=1)

    # b. 再对所有天求平均，得到最终标量
    final_corr = np.nanmean(daily_avg_corr)

    return final_corr


import numpy as np

def cs_zscore(data, axis=-1):
    """
    安全的横截面 Z-Score 标准化
    1. 如果截面全为 NaN，返回全 NaN。
    2. 如果截面所有值相等（如全为 0），标准差为 0，返回全 NaN。
    """
    # 1. 计算均值和标准差（keepdims=True 方便广播）
    mu = np.nanmean(data, axis=axis, keepdims=True)
    std = np.nanstd(data, axis=axis, keepdims=True)

    # 2. 识别无效的截面：标准差为 0（全相等）或 标准差为 NaN（全为 NaN）
    # 不再使用 + eps，因为我们希望分母在异常时变为 NaN
    invalid_mask = (std == 0) | np.isnan(std)

    # 3. 将无效的标准差替换为 NaN，这样除法结果自然就是 NaN
    safe_std = np.where(invalid_mask, np.nan, std)

    return (data - mu) / safe_std


def cs_mad_zscore(data, axis=-1, constant=1.4826):
    """
    针对多维数组的稳健 Z-score。

    参数:
    - data: 输入数组（例如 shape 为 [天, 分钟, 股票]）
    - axis: 指定横截面维度，默认为 -1（最后一维，即股票维度）
    - constant: 缩放因子，正态分布下默认为 1.4826
    """
    # 转换为 numpy 数组
    x = np.asanyarray(data)

    # 1. 计算中位数，使用 keepdims=True 保证维度对齐 (T, M, 1)
    median = np.nanmedian(x, axis=axis, keepdims=True)

    # 2. 计算 MAD
    abs_deviation = np.abs(x - median)
    mad = np.nanmedian(abs_deviation, axis=axis, keepdims=True)

    # 3. 计算稳健标准差
    robust_std = mad * constant

    # 4. 稳健除法
    # 创建一个全为 NaN 的结果数组
    result = np.full_like(x, np.nan, dtype=float)
    # 只有当 robust_std > 0 时计算，避免除以 0 或 NaN
    # 注意: robust_std 的 shape 是 (T, M, 1)，通过广播匹配 (T, M, N)
    condition = (robust_std > 0) & ~np.isnan(robust_std)
    return np.divide(x - median, robust_std, out=result, where=condition)

import numpy as np

def cs_clip(data, n_std=3.0, axis=-1):
    """
    基于均值和标准差的横截面截断（去极值）
    注意：-1 才是股票的维度
    """
    mu = np.nanmean(data, axis=axis, keepdims=True)
    std = np.nanstd(data, axis=axis, keepdims=True)
    lower = mu - n_std * std
    upper = mu + n_std * std

    # 执行截断
    return np.clip(data, lower, upper)


def cs_mad_clip(data, n=5.0, axis=-1):
    """
    中位数绝对偏差去极值
    阈值范围：[M - n*1.4826*MAD, M + n*1.4826*MAD]
    """
    # 1. 计算截面中位数 M
    m = np.nanmedian(data, axis=axis, keepdims=True)

    # 2. 计算绝对偏差的中位数 MAD
    # 1.4826 是正态分布的补偿系数
    mad = np.nanmedian(np.abs(data - m), axis=axis, keepdims=True)

    lower = m - n * 1.4826 * mad
    upper = m + n * 1.4826 * mad

    return np.clip(data, lower, upper)

import numpy as np

def cs_rank_power(data, p=1.0, axis=-1):
    """
    向量化 Rank-0.5 + 幂次变换，速度比 apply_along_axis 快 10-50 倍
    """
    mask = ~np.isnan(data)
    # 创建填充了无穷大的临时数组，确保 NaN 在排序时被排到最后
    temp = np.where(mask, data, np.inf)

    # 二次 argsort 技巧实现向量化 Rank
    # 对指定 axis 独立进行
    ranks = temp.argsort(axis=axis).argsort(axis=axis).astype(float)

    # 计算每个截面的有效数据量
    counts = mask.sum(axis=axis, keepdims=True)

    # 归一化到 (-0.5, 0.5)
    # 计算公式：(rank + 0.5) / count - 0.5
    res = (ranks + 0.5) / np.where(counts > 0, counts, 1) - 0.5

    # 恢复 NaN 并执行幂次变换
    res[~mask] = np.nan
    return np.sign(res) * (np.abs(res) ** p)


def fillna(data):
    return np.nan_to_num(data, nan=0)  # 注意这里必须写 nan=0，否则会把 copy 的值当作 0，从而修改原数据。


import numpy as np
from sklearn.preprocessing import QuantileTransformer

def cs_quantile_norm(data, n_quantiles=None, random_state=42):
    """
    使用 sklearn 对股票截面进行 Rank-Gauss 正态化

    参数:
    data: np.ndarray, 形状可以为 (T, M, N) 或 (T*M, N)
    n_quantiles: 分位数数量, 默认设为股票数量 N
    """
    print(f"--- [Input Shape: {data.shape}] ---")
    orig_shape = data.shape

    # 1. 统一转换为 2D: (Time_Steps, N_Stocks)
    # 如果输入是 (T, M, N) -> (T*M, N)
    if len(orig_shape) == 3:
        T, M, N = orig_shape
        data_2d = data.reshape(-1, N)
    else:
        data_2d = data
        N = orig_shape[1]

    # 2. 准备 QuantileTransformer
    # 如果不指定 n_quantiles, 默认使用股票数量 N (或者是样本量较小时的 1000)
    if n_quantiles is None:
        n_quantiles = max(10, N)

    qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(n_quantiles, data_2d.shape[0]),  # 确保不超过样本数
        copy=True,
        random_state=random_state
    )

    # 3. 关键步骤: 转置处理
    # sklearn 处理列。我们要处理截面 (行), 所以先转置成 (N, Time_Steps)
    # 此时每一列就是一个时间点, 包含了所有股票的数据
    data_transposed = data_2d.T

    # 4. 执行转换
    # 转换后, 每一个时间点 (列) 内的股票分布都会变成标准正态
    data_norm_transposed = qt.fit_transform(data_transposed)

    # 5. 转置回来并恢复原始形状
    res = data_norm_transposed.T
    return res.reshape(orig_shape)


