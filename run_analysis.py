"""一键运行报告中的全部分析。

用法：
    python run_analysis.py

脚本会自动读取 lastfm_asia/lasftm_asia/ 下的原始数据，重新生成 results/
与 figures/。
"""

from src.lastfm_study import main


if __name__ == "__main__":
    main()
