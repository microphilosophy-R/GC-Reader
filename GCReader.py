# %% 用斜率判定色谱峰起点终点并计算峰面积（适用于单个 CSV 文件）

import pandas as pd
import numpy as np
import sys  # 用于实现 'error' 退出功能

# %% 1. 读取 CSV 数据                                                       # 第一步：读取你的色谱数据

# 指定 CSV 文件路径（这里改成你自己的文件名）
# 注意：Python 中路径最好使用 r'' (原始字符串) 或 '/'
filePath = r'F:\科研\氢能\课题研究\01实验研究\液氮温区小实验台\实验数据\数据分析\Matlab程序\6.csv'
# 例如： filePath = r'C:\data\chrom1.csv';

try:
    # opts = detectImportOptions(filePath, 'NumHeaderLines', 0);           # 自动检测导入选项（包括中文表头）
    # dataTable = readtable(filePath, opts);                               # 按照检测到的选项读取为表格
    # Pandas 的 read_csv 功能强大，header=None 对应 MATLAB 的 'NumHeaderLines', 0
    dataTable = pd.read_csv(filePath, header=None)
except FileNotFoundError:
    print(f"错误：文件未找到 {filePath}")
    sys.exit()  # 退出脚本
except Exception as e:
    print(f"读取文件时出错： {e}")
    sys.exit()

# t = dataTable{:,1};                                                  # 第一列为时间（分钟）
# y = dataTable{:,2};                                                  # 第二列为信号值（微伏）
# .iloc[:, 0] 选择第一列，.values 将其转换为 NumPy 数组
t = dataTable.iloc[:, 0].values
y = dataTable.iloc[:, 1].values

dt = t[1] - t[0];                                                    # 采样时间间隔（假设等间隔），例如 0.0017 min

# %% 2. 信号预处理：平滑 + 计算斜率                                           # 第二步：对信号做一点平滑，然后计算斜率

# y_smooth = movmean(y, 5);                                            # 使用窗口=5的滑动平均对信号平滑，减小噪声
# 我们用 pandas 的 rolling mean (center=True 模拟 MATLAB 奇数窗口的行为)
# .fillna(method='bfill').fillna(method='ffill') 用于填充边缘的 NaN 值
y_smooth_series = pd.Series(y).rolling(window=5, center=True).mean()
y_smooth = y_smooth_series.fillna(method='bfill').fillna(method='ffill').values

# dy = gradient(y_smooth, dt);                                         # 用梯度函数计算 dy/dt（即斜率，信号随时间的变化率）
dy = np.gradient(y_smooth, dt)

# %% 3. 估计斜率噪声水平，自动给出阈值                                        # 第三步：估计哪种斜率属于“噪声”，从而自动生成阈值

N = len(y)                                                       # 数据点数量
# MATLAB [1:300] 对应 Python [0:300] (即 slice(0, 300))
noise_slice = slice(0, 300)                                      # 取前 300 点当作“无峰噪声区域”（可根据实际调整）

y_noise = y[noise_slice]
sigma_y = np.std(y_noise)

dy_noise = dy[noise_slice]                                            # 取出这些区域的斜率值
sigma_dy = np.std(dy_noise)                                            # 计算斜率的标准差，作为噪声水平的估计

k = 10;                                                               # 设定斜率阈值倍数 k（3 表示 3σ，类似“信噪比门限”）
pos_th =  k * sigma_dy;                                              # 上升段斜率阈值（正峰时用正的）

# %% 5. 计算基线（左右两端取平均法）                                          # 第五步：估计基线并做基线校正

baseline_left  = np.mean(y[0:300]);                               # 用前300点平均值作为左侧基线
baseline_right = baseline_left;                                 # 用后300点平均值作为右侧基线
# 备注：原MATLAB脚本的 *注释* 说“用后300点”，但 *代码* 写的是 baseline_right = baseline_left。这里遵循 *代码* 逻辑。
baseline = (baseline_left + baseline_right) / 2;                     # 左右两端基线再取平均，作为整体基线水平

# %% 4. 找峰的起点和终点（这里假设是一个“正峰”）                              # 第四步：根据斜率阈值自动判定峰的起点与终点

# ... (MATLAB 中的注释) ...

# 4.1 找峰起点（上升段）
# rise_idx = find(dy > pos_th, 1, 'first');                            # 找到第一个斜率大于正阈值的位置，作为峰的起始附近
try:
    # np.where 返回一个元组，[0] 是索引数组
    rise_idx_all = np.where(dy > pos_th)[0]
    if rise_idx_all.size == 0:
        raise IndexError  # 如果没找到，手动触发异常
    rise_idx = rise_idx_all[0]  # 取第一个
except IndexError:
    # error('没有找到明显的上升段，可能没有峰或阈值太高，请调整 k 或检查数据');
    print('错误：没有找到明显的上升段，可能没有峰或阈值太高，请调整 k 或检查数据')
    sys.exit()

# 4.2 找峰开始下降的点
# descend_start_idx = find(dy < 0 & (1:N)' > rise_idx, 1, 'first');        # 在 rise_idx 之后，找第一个斜率小于零的位置
try:
    # (1:N)' > rise_idx 意思是索引要大于 rise_idx
    indices_after_rise = np.arange(N) > rise_idx
    condition = (dy < 0) & indices_after_rise
    descend_start_idx_all = np.where(condition)[0]
    if descend_start_idx_all.size == 0:
        raise IndexError
    descend_start_idx = descend_start_idx_all[0]
except IndexError:
    # error('没有找到明显的下降段，可能峰没有完整回到基线，或阈值设置不合适');
    print('错误：没有找到明显的下降段，可能峰没有完整回到基线，或阈值设置不合适')
    sys.exit()

# 4.3 找峰终点（下降段）
fall_idx = None;                                              # 先把终点索引设为空
search_start = descend_start_idx;   # 从开始下降的这个点往后开始找终点
found_end = False
# MATLAB for n = search_start : (N-5) -> n 的最大值是 N-5
# Python range(start, stop) -> stop 是不包含的
# 所以 range(search_start, N - 5) 对应的 n 最大值是 N-6，
# 此时 n+5 对应 n+5 (索引 N-1)，y[n+1:n+6] 对应 y[N-5:N]，是最后5个点。
# 这似乎与MATLAB的 y(n+1 : n+5) 在 n=N-5 时取 y(N-4:N) 不完全一致。
# 遵循MATLAB的逻辑：n 的最大值是 N-5。
for n in range(search_start, N - 5):                       # 从 search_start 开始，一直到 N-6 (N-5不包含)
    next5 = y[n+1 : n+6]                                   # 取 n 点之后的 5 个点：y[n+1] ~ y[n+5]
    avg_next5 = np.mean(next5)                                # 计算这 5 个点的平均值

    if avg_next5 <= baseline + sigma_y:                         # 如果这 5 个点的平均值 小于 基线值
        fall_idx = n + 10;                                       # 按你的定义：此时的 n + 10 即为终点 (遵循原脚本逻辑)
        found_end = True
        break;                                              # 找到第一个满足条件的 n 就退出循环

if not found_end:                                        # 如果整个循环都没找到符合条件的 n
    # error('按照“n点以后5个点平均值达到基线值附近”的规则，没有找到终点');
    print('错误：按照“n点以后5个点平均值达到基线值附近”的规则，没有找到终点')
    sys.exit()

# 4.4 为了更稳妥，向前向后再扩展一点积分范围
margin_time = 0.02;                                                  # 两侧各扩展 0.02 min 的时间作为缓冲（可根据峰宽调整）
margin_pts  = round(margin_time / dt);                               # 把时间换算成点数

start_idx = max(0, rise_idx - margin_pts);                           # 真正用于积分的起始索引（防止小于 0）
end_idx   = min(N, fall_idx + margin_pts);                           # 真正用于积分的终止索引（防止超过 N）

# 确保索引有效
if end_idx <= start_idx:
    print(f"错误：计算得到的终点索引({end_idx})小于或等于起点索引({start_idx})")
    sys.exit()


# y_seg = y(start_idx:end_idx);                                        # 取出峰所在区间的原始信号
# t_seg = t(start_idx:end_idx);                                        # 对应的时间向量
# Python 切片 [a:b] 不包含 b
y_seg = y[start_idx:end_idx];
t_seg = t[start_idx:end_idx];

y_corr = y_seg - baseline;                                           # 将该区间信号减去基线，得到校正后的峰形

# %% 6. 积分求峰面积（正峰）                                                 # 第六步：对基线校正后的峰做积分，得到面积

# 对于正峰：我们只考虑高于基线的部分
y_corr_positive = y_corr.copy();                                     # 复制一份校正后的信号
y_corr_positive[y_corr_positive < 0] = 0;                            # 所有小于 0 的值置为 0（不让噪声负偏抵消面积）

# t_seg = t_seg * 60;                                                  # 转化成s
# 备注：原MATLAB脚本中有 t_seg = t_seg * 60; 这一行，但最后的打印单位是 "微伏·分钟"。
# 这是一个矛盾。为了保持最终单位为 "微伏·分钟"，我们 *不* 乘以60，使用 t_seg (单位: 分钟) 进行积分。
peak_area = np.trapz(y_corr_positive, t_seg);                       # 用梯形积分 trapz 计算峰面积（单位：微伏·分钟）
# 注意: np.trapz 的参数顺序是 (y, x)，与 MATLAB 的 trapz(x, y) 相反。

# %% 7. 打印结果                                                              # 第七步：在命令行输出结果

# fprintf('积分起点时间：%.4f min （索引 %d）\n', t(start_idx), start_idx);  # 打印积分起点的时间和索引
# Python 使用 f-string 格式化，索引是 0-based
print(f'积分起点时间：{t[start_idx]:.4f} min （索引 {start_idx}）')

# fprintf('积分终点时间：%.4f min （索引 %d）\n', t(end_idx), end_idx);      # 打印积分终点的时间和索引
# 备注：在MATLAB中，t_seg = t(start_idx:end_idx) 包含 end_idx。
# 在Python中，t_seg = t[start_idx:end_idx] 不包含 end_idx。
# 最后一个被包含的点是索引 end_idx - 1
print(f'积分终点时间：{t[end_idx-1]:.4f} min （索引 {end_idx-1}）')

# fprintf('估计的基线：%.2f 微伏\n', baseline);                              # 打印估计的基线值
print(f'估计的基线：{baseline:.2f} 微伏')

# fprintf('峰面积（正峰）：%.2f 微伏·分钟\n', peak_area);                    # 打印计算出的峰_
print(f'峰面积（正峰）：{peak_area:.2f} 微伏·分钟')