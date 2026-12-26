# 无显式推理的人脸重建实验

阅读顺序为随附的中文报告、METHOD.md、两组原始 CSV 与统计结果。数据均为仿真人脸参数与合成截图。报告中的百分比是本次设备实测。再次生成时硬件和批次调度可能改变模型输出。

## 文件

- direct/plan.txt 是受控试验计划，direct/native_plan.txt 是后续端到端试验计划，direct/extra_plan.txt 是扩大图库及排名复核的说明。带 fixed 的清单可检查对应阶段脚本和方案。
- direct/inputs 保存截图局部和初始估计。direct/results 下有受控读回原始响应，A、N、B 是三种基本格式，D、W 为诊断组。direct/vision 下是单个部位直接估参结果，direct/native 下是端到端两阶段的原始请求材料和回答。u 和 l 分别代表上半脸和下半脸。所有提示、输出规则和采样参数可由对应脚本检查。
- direct/score 与 direct/native_score 中，raw.csv 为逐个身份和轮次的测量，summary.json 为各项均值、组间差值和区间，wider.csv 与 wider.json 对应全库和近邻排序。首选命中为 hit，数字越大越好。rank、vd、rmse、mae_full 越小越好。vd 是 468 个对应顶点的平均位移长度，单位为模板坐标。mae_full 是十个参数的平均绝对误差。firsthit 是笔记里的上半脸与生成真值的逐项符合率，retain 是从笔记读回的逐项符合率，fullhit 是最终十项与真值的逐项符合率，exact 要求十项全中。native_score/usage.csv 记录每轮实际生成量和不同笔记数量。shuffle.json 记录身份打乱的诊断。
- CSV 中 source、gt、out、est、note5 是保留前导零的字符串，使用表格软件时请把这些列按文本导入。rep、display、who 从零起算，依次是轮次、展示位和原始抽样顺序。id 是合成身份编号。端到端 JSON 文件名的轮次与输入图文件名从 1 起算。所有组间统计量以代码组 B 减去相应对照，详细字典中的 A 指该项对照。
- fine/obs 是六次换序后的合成截图和两张参考图。fine/private/key.json 仅在评分中用到。生成脚本是 fine/trials.py，复核现有结果无需重新生成截图。direct/logs 为运行日志摘录，模型及依赖的校验散列分目录存放。未经许可的权重不随包分发。参见 NOTICE.txt。
- direct/examples 显示第一轮首张脸的相同视角渲染，用于核对参数，不参与评分。direct/report.py 用 WeasyPrint 和 Noto Sans CJK SC 重排本次归档报告。部分数字来自原始实验的固定文字，不能直接当作新一轮结果生成器。

## 复核和重跑

在 Linux 上从仓库根目录进入 `face_memory/direct` 文件夹。推荐 Python 3.12，在副本中操作。

1. 仅做离线核对。安装 NumPy 后执行 `bash repeat.sh check`。检查脚本读取笔记、原始响应和已有评分，重新核对身份、调用参数、精确率、排名、主要差值与区间。它不重新调用神经网络。运行 `python shuffle.py` 可重算身份置换诊断。
2. 全量重算识别。需要 g++、`pip install -r ../requirements.txt` 以及网络。检查相应权重的使用条件后执行 `bash repeat.sh scores`。脚本下载缺失的识别权重、验证哈希、编译光栅器，按已有输出重算排名。首次执行要创建图库并可能耗时数分钟。此步骤也会重算身份置换和示例。如需从合成图重新估计，安装 ImageMagick 后执行 `python estimate.py`。截图和估计随包提供。
3. 重新请求本地模型。需要 Linux x86-64、curl、网络以及空闲端口 18389。模型文件和服务器二进制共约 1.6 GB，预留额外空间和运行内存。脚本使用固定的 `/tmp/inference` 路径，建议在独立的单用户环境执行 `bash repeat.sh models` 下载并核验，再执行 `bash repeat.sh inference`。脚本在 direct 的同级新建运行目录，保留原始结果。进入新运行目录后按上一步重算评分。若下载源发生变化，须使用与随包散列相同的文件。首次模型运行不需要付费 API。命令需要能在同一进程环境内通过回环地址访问服务器。

脚本仅用于复现实验。单项截图与图组同时在结果中保留，便于判断重复模板、刻度转换和视觉估计三个环节各自造成的影响。
