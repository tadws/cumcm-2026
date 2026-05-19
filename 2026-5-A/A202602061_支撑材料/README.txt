============================================================
  长江流域人类活动对长江渔业生态影响的动力学建模与评估
  支撑材料说明
============================================================

论文编号: A202602061
参赛队号: 202602061
题号: A

提交说明:
  - 正文: 提交 A202602061.pdf（由 A202602061.tex 编译生成，.tex 为开发源文件，不提交）
  - 支撑材料: 提交本目录（A202602061_支撑材料/）
  - 编译配置: final_submit_work/ 下的 .latexmkrc 和 .vscode/ 为本地开发辅助，不提交

============================================================
  文件结构
============================================================

A202602061_支撑材料/
├── README.txt              本说明文件
├── code/                   模型源代码（Jupyter Notebook + Python脚本）
│   ├── Q1_Model.ipynb      模型一：双物种基线模型（交互式）
│   ├── Q2_Model.ipynb      模型二：Allee效应捕食者-猎物模型（交互式）
│   ├── Q3_Model.ipynb      模型三：三级食物链与恢复力（交互式）
│   ├── Q4_Model.ipynb      模型四：稳定性分析（交互式）
│   ├── Q5_Model.ipynb      模型五：人类活动与入侵物种综合模型（交互式）
│   ├── appendix_Q1.py      模型一完整可运行脚本（附录B引用）
│   ├── appendix_Q2.py      模型二完整可运行脚本（附录B引用）
│   ├── appendix_Q3.py      模型三完整可运行脚本（附录B引用）
│   ├── appendix_Q4.py      模型四完整可运行脚本（附录B引用）
│   └── appendix_Q5.py      模型五完整可运行脚本（附录B引用）
├── data/                   参考数据
├── results/final_figures/  论文正文图与全部附图（28张PNG，含1张模型框架图）
├── environment/
│   └── requirements.txt    Python依赖库
└── PARAMETER_REFERENCE.md  全局参数参考文档（42个参数）

============================================================
  运行环境
============================================================

- Python 3.9+ (已确认: Python 3.9.12 通过)
- 依赖库见 environment/requirements.txt
- 已确认依赖版本: numpy 2.0.2, scipy 1.13.1, matplotlib 3.9.4, jupyter 1.1.1
- 推荐IDE: VSCode + LaTeX Workshop 插件（论文编译）+ Python/Jupyter 插件（模型运行）

============================================================
  各代码文件说明
============================================================

Q1_Model.ipynb: 双物种(X,Y)基线模型，含禁渔前后对比。
Q2_Model.ipynb: 捕食者-猎物(Y,Z)模型，含Allee效应。
Q3_Model.ipynb: 三级食物链(X,Y,Z)模型，含R(t)/V(t)指标。
Q4_Model.ipynb: 稳定性分析，含Jacobian特征值和分岔扫描。
Q5_Model.ipynb: 四物种(X,Y,Z,W)综合模型，四情景对比。

每个Notebook可独立运行。运行前请安装依赖: pip install -r environment/requirements.txt
所有图表均采用中文标注（坐标轴、标题、图例），与论文正文语言一致。

appendix_Q1.py~Q5.py 为与上述Notebook对应的纯Python脚本（附录B \lstinputlisting引用源）。
每个.py脚本开头已包含 os.chdir() 自动定位工作目录，可从任意路径直接运行：
  cd code/
  python appendix_Q1.py
运行后自动创建 results/final_figures/ 目录并生成（覆盖）所有图表PNG文件。
所有图表均采用中文标注，与Notebook版本输出完全一致。
每个文件包含：完整参数系统、基础生态函数、ODE数值求解（solve_ivp + RK45）、
全部可视化图表生成代码、灵敏度分析及结果输出。

============================================================
  运行顺序
============================================================

各Notebook相互独立，可按任意顺序运行。建议按Q1→Q5顺序。

============================================================
  论文图表复现
============================================================

论文正文使用8张图（见results/final_figures/）：
- 图1: q1_fishing_ban_comparison.png (Q1 Notebook生成)
- 图2: q0_framework_diagram.png (模型框架图，Python/matplotlib生成，展示X→Y→Z食物链结构、W入侵路径及GA增长、Holling-III捕食、Allee效应、动态K(t)等核心机制)
- 图3: q2_allee_recovery_curve.png (Q2 Notebook生成)
- 图4: q3_three_trophic_time_series.png (Q3 Notebook生成)
- 图5: q3_resilience_vulnerability.png (Q3 Notebook生成)
- 图6: q4_eigenvalue_analysis.png (Q4 Notebook生成)
- 图7: q4_bifurcation_analysis.png (Q4 Notebook生成)
- 图8: q5_four_scenario_comparison.png (Q5 Notebook生成)

============================================================
  正文图与附图对应
============================================================

正文使用8张图：
  图1: q1_fishing_ban_comparison.png  (Q1生成 — 禁渔前后Y(t)对比)
  图2: q0_framework_diagram.png       (Python/matplotlib生成 — 模型框架图)
  图3: q2_allee_recovery_curve.png    (Q2生成 — Z的Allee恢复曲线)
  图4: q3_three_trophic_time_series.png  (Q3生成 — XYZ三级食物链时间序列)
  图5: q3_resilience_vulnerability.png   (Q3生成 — 恢复力R(t)与脆弱性V(t))
  图6: q4_eigenvalue_analysis.png     (Q4生成 — Jacobian特征值分析)
  图7: q4_bifurcation_analysis.png    (Q4生成 — theta分岔扫描)
  图8: q5_four_scenario_comparison.png  (Q5生成 — 四情景综合对比)

以下20张图为附图（未入正文，供评审参考）：
  Q1附图(4): q1_time_series_X_Y.png, q1_four_panel_overview.png,
             q1_dual_axis_analysis.png, q1_sensitivity_analysis.png
  Q2附图(4): q2_YZ_time_series.png, q2_four_panel_comparison.png,
             q2_sensitivity_analysis.png, q2_parameter_space_scan.png
  Q3附图(3): q3_ban_comparison_XYZ.png, q3_sensitivity_analysis.png,
             q3_comprehensive_panel.png
  Q4附图(6): q4_stability_six_panel.png, q4_theta_parameter_scan.png,
             q4_oscillation_chaos.png, q4_phase_portrait_xy.png,
             q4_phase_portrait_yz.png, q4_time_series_comparison.png
  Q5附图(3): q5_dynamic_K_environment.png, q5_four_species_time_series.png,
             q5_invasive_species_analysis.png

运行Notebook或.py脚本均会重新生成（覆盖）所有图片至 results/final_figures/。

============================================================
  论文参考文献
============================================================

正文参考文献共8条（含7篇期刊论文[J]和1篇政府报告[R]），按引用顺序排列：
  [1] mara2024 — 农业农村部. 2024年长江流域水生生物资源及生境状况公报[R]
  [2] xiong2026 — Xiong et al. Science, 2026: 长江禁渔阻止70年生物多样性下降[J]
  [3] luo2025 — Luo et al. Frontiers in Marine Science, 2025: 刀鲚资源恢复评估[J]
  [4] yang2024 — Yang et al. Water, 2024: 草海稳态转换[J]
  [5] wang2021 — Wang et al. Scientific Data, 2021: 全球湖泊FUI数据集[J]
  [6] zhao2025 — Zhao et al. Ecological Indicators, 2025: 长江水质改善与生态惯性[J]
  [7] wan2025 — 万朝阳等. 水产学报, 2025, 49(8): 089306 长江外来鱼类生态风险评估[J]
  [8] xia2024 — Xia et al. Rev. Fish Biol. Fish., 2024: 基于性状的鱼类群落恢复检测[J]

格式严格遵循GB/T 7714标准：期刊论文以[J]标识，报告以[R]标识；
英文文献作者采用"姓在前名在后"原则。全部文献均经联网检索验证。

============================================================
  附录说明
============================================================

============================================================
  LaTeX 编译说明
============================================================

论文 A202602061.tex 使用 XeLaTeX 编译（两遍以解析交叉引用）。
父目录 final_submit_work/ 下已配置 .latexmkrc（$pdf_mode=5, xelatex）和 .vscode/settings.json
（xelatex x2 recipe）作为本地开发辅助——这两个配置文件不提交，仅提交 PDF + 支撑材料。

由于 VSCode LaTeX Workshop 的 latexmk 无法正确处理含中文字符的文件路径
（xeCJK 会将 "支撑材料" 展开为 \CTEX@char@nnn 内部记号，导致 \includegraphics
和 \lstinputlisting 无法解析），请在终端使用命令行编译：

  cd final_submit_work/
  xelatex -interaction=nonstopmode A202602061.tex
  xelatex -interaction=nonstopmode A202602061.tex

清理编译临时文件：
  rm -f A202602061.aux A202602061.fdb_latexmk A202602061.fls A202602061.log A202602061.out A202602061.synctex.gz

VSCode 中可预览已编译的 PDF（LaTeX Workshop 的 PDF viewer 正常工作），
但编译步骤必须在终端执行。

论文附录包含：
- 附录A：42个主要参数汇总表（含Q3恢复力/脆弱性指标参数6个、Q5污染情景参数2个），使用longtable环境支持跨页显示
- 附录B：5个模型的完整可运行Python源代码（appendix_Q1.py~Q5.py，含基础生态函数、完整参数系统、ODE数值求解、所有图表生成代码、灵敏度分析及结果输出；亦可运行code/目录下的Jupyter Notebook交互式版本）
