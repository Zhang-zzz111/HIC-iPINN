"""Export the three new rise cases and the unchanged drawdown comparison."""
from pathlib import Path
import json
import shutil
import sys
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import run_rise_stability as task

OUT = Path(__file__).resolve().parent
verification = task.read("solver_verification.json")
assert verification["status"] == "PASS"
rise = task.read("factor_of_safety_summary.json")
fall = json.loads((task.PREVIOUS / "factor_of_safety_summary.json").read_text(encoding="utf-8"))
rows = []
for label, data, right_head in [("Rise", rise, 157.0), ("Drawdown", fall, 195.0)]:
    for item in data:
        rows.append(dict(Case=label, Rate_m_per_d=item["rate_m_d"], Day=item["final_day"],
                         Reservoir_level_m=item["final_reservoir_level_m"],
                         FoS_GeoStudio_head=item["final_GeoStudio_FoS"],
                         FoS_HIC_iPINN_head=item["final_HIC_iPINN_FoS"],
                         Transient_FoS_MAE=item["transient_FoS_MAE"],
                         Right_total_head_m=right_head))
frame = pd.DataFrame(rows)
frame.to_csv(OUT / "Table_rise_and_drawdown_FoS.csv", index=False, encoding="utf-8-sig")
frame[frame.Case == "Rise"].to_csv(OUT / "Table_rise_FoS.csv", index=False, encoding="utf-8-sig")

header = "| 工况 | 速率（m/d） | 时刻（d） | 库水位（m） | GeoStudio水头对应安全系数 | HIC-iPINN水头对应安全系数 | 瞬态安全系数平均绝对差 |"
divider = "|---|---:|---:|---:|---:|---:|---:|"
table = [header, divider]
for r in rows:
    table.append(f"| {'上升' if r['Case']=='Rise' else '下降'} | {r['Rate_m_per_d']:.1f} | {r['Day']} | {r['Reservoir_level_m']:.1f} | {r['FoS_GeoStudio_head']:.5f} | {r['FoS_HIC_iPINN_head']:.5f} | {r['Transient_FoS_MAE']:.6f} |")

note = "注：两列安全系数均由SLOPE/W简化Janbu法计算，仅压力水头来源不同。平均绝对差按各工况第1天至表列时刻的逐日结果等权计算，不含初始时刻。安全系数对应既定的2.3°滑面、力学参数及受力边界。"
quality = verification["separate_time_step_diagnostic"]
report = f"""上升工况稳定性补充计算与核查说明

完成状态：三个上升工况已完成，共57组成对时刻、114个SLOPE/W分析，其中54组为瞬态时刻。

数据与版本
使用原始GeoStudio上升0.8、2.7和4.7 m/d工程的node.csv，总水头减原节点高程得到压力水头。
有效含水率函数：theta_r=0.08，theta_s=0.45，a=10 kPa，n=2；Ks=0.58 m/d。
原始网格6601节点、6400个四节点单元；从161个滑面节点传递孔隙水压力。
HIC-iPINN沿用已同步的上升代码和第30000轮权重，并使用原稳态初始场权重。未重新训练。
复现已有独立上升预测时，压力水头平均绝对差为{task.read('hydraulic_version_verification.json')['cached_prediction_reproduction_MAE_m']:.8f} m。

边界与力学参数
左侧总水头H(t)=145+v*t m；右侧总水头157 m。
右侧总水平应力=K0*[18.5*(220-z)-9.807*max(157-z,0)]+9.807*max(157-z,0)。
K0=1-sin(15°)=0.7411809549。右侧有效土压力与水压力分别计算；左侧采用相应库水位的静水压力。
上边界附加荷载为零，域内土体自重计入。土体重度18.5 kN/m³，水重度9.807 kN/m³。
沿用已确认的2.3°土体—基岩分界面，界面黏聚力0 kPa、摩擦角15°。
力学参数及设定来源沿用已完成的下降分析，详见calculation_protocol.json。
相同工况的两种水头输入采用相同机械设置。滑面等效压水线仅用于传递孔压。

对比结果
{chr(10).join(table)}

{note}

结果核查
每个分析均核对滑面孔压、两侧规定合力、切片有效法向应力及强度参数。
全部114个分析通过检查；与原始几何下独立力平衡核算的安全系数平均绝对差为{verification['MAE_against_exact_original_geometry_FoS']:.10f}。
孔压传递平均绝对差为{verification['pressure_transfer_MAE_kPa']:.10f} kPa。

原参考数据的一项质量记录
原始0.8 m/d工况第11天记录3个未收敛节点，其三处较大的迭代变化位于滑面上方约32—35 m处。
该时刻161个滑面节点的末次迭代压力水头平均绝对变化为{quality['original_day11_basal_iteration_head_change_MAE_m']:.10f} m。
为核查其影响，另存同一工程，将时间步由1天缩短为0.5天进行独立诊断；诊断的所有时间步均无未收敛节点记录。
第11天两种时间步对应的滑面压力水头平均绝对差为{quality['Day11']['basal_head_MAD_m']:.7f} m，独立力平衡安全系数差为{quality['Day11']['absolute_FoS_difference']:.8f}。
第1—37天的安全系数平均绝对差为{quality['transient_FoS_MAD']:.8f}。
该诊断仅用于核查；正式对比表继续采用原始GeoStudio参考数据，没有替换参考场或剔除第11天。
详细结果保存在reference_timestep_check_0p8目录。

文件保护与输出
全部新增文件位于本独立目录。{verification['protected_original_files']}个受保护文件的校验值保持一致，原GeoStudio数据、HIC权重及下降计算结果均未覆盖。
Table_rise_and_drawdown_FoS.csv：上升与下降合并表；下降数值直接读取已完成结果。
Table_rise_FoS.csv：仅新增三个上升工况。
factor_of_safety_timeseries.csv：上升逐日安全系数及误差。
HIC_GeoStudio_rise_interface_farfield.gsz：新增原生SLOPE/W工程和结果。
run_rise_stability.py：输入核对、HIC推理、SLOPE/W计算及校验代码。
check_original_convergence.py：原参考数据时间步核查代码。
solver_verification.json：逐项核验结论。
"""
(OUT / "对比结果与核查说明.txt").write_text(report, encoding="utf-8-sig")

provenance = OUT / "frozen_model_and_source"
provenance.mkdir(exist_ok=True)
copied = []
for source, target_name in [(task.SRC, "original_rise_hic_source.py"),
                            (task.CKPT, "rise_best_route1.pt"),
                            (task.IC_CKPT, "rise_steady_initial.pt"),
                            (task.GEO, "original_rise.xml")]:
    dest = provenance / target_name
    assert not dest.exists()
    shutil.copy2(source, dest)
    assert task.sha(dest) == task.sha(source)
    copied.append(dict(source=str(source), frozen_copy=str(dest), sha256=task.sha(dest)))
task.save("frozen_model_manifest.json", copied)
task.verify_hashes(task.read("protected_original_hashes.json"))
assert frame.shape == (6, 8)
print(chr(10).join(table))
print(note)
print("Report:", OUT / "对比结果与核查说明.txt")
