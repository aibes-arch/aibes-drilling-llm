#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
钻井领域 SFT 数据集生成器

基于公开权威资料（GB/T 31033、SY/T 6426、IADC WellSharp、IWCF、SPE/IADC 等）
整理的工况判定规则，自动生成高质量 instruction 数据。

输出格式：Alpaca（instruction/input/output/system），可直接用于 LLaMA-Factory。
"""

import json
import random
import os
from pathlib import Path

SEED = 42
TRAIN_SIZE = 1200
TEST_SIZE = 300

SYSTEM_PROMPT = (
    "你是一名石油钻井工程专家助手，熟悉 GB/T 31033、SY/T 6426、IADC WellSharp "
    "等井控与钻井规范。请根据给定的钻井参数、工况描述或资料，给出准确、安全、可追溯的判断与建议。"
)

NORMAL_LABELS = ["钻进", "起钻", "下钻", "循环", "划眼", "接单根", "静止"]
RISK_LABELS = ["溢流风险", "漏失风险", "气侵风险", "卡钻风险", "井壁失稳风险"]

# ---------------------------------------------------------------------------
# 传感器参数化样本
# ---------------------------------------------------------------------------
PARAM_NAMES = ["WOB", "RPM", "SPP", "FlowIn", "HookSpeed", "ROP"]
PARAM_UNITS = {"WOB": "kN", "RPM": "rpm", "SPP": "MPa", "FlowIn": "L/s", "HookSpeed": "m/min", "ROP": "m/h"}


def _fmt_param(name, value):
    return f"{name}={value:g}{PARAM_UNITS[name]}"


def _param_str(params):
    return ", ".join(_fmt_param(k, params[k]) for k in PARAM_NAMES)


def generate_normal_params(rng: random.Random):
    """生成正常工况参数并返回类别与参数。"""
    label = rng.choice(NORMAL_LABELS)
    if label == "钻进":
        params = {
            "WOB": rng.uniform(30, 160),
            "RPM": rng.uniform(40, 150),
            "SPP": rng.uniform(8, 22),
            "FlowIn": rng.uniform(15, 45),
            "HookSpeed": rng.uniform(-0.5, 0.5),
            "ROP": rng.uniform(2, 25),
        }
    elif label == "起钻":
        params = {
            "WOB": 0,
            "RPM": 0,
            "SPP": 0,
            "FlowIn": 0,
            "HookSpeed": rng.uniform(5, 25),
            "ROP": 0,
        }
    elif label == "下钻":
        params = {
            "WOB": 0,
            "RPM": 0,
            "SPP": 0,
            "FlowIn": 0,
            "HookSpeed": rng.uniform(-25, -5),
            "ROP": 0,
        }
    elif label == "循环":
        params = {
            "WOB": 0,
            "RPM": 0,
            "SPP": rng.uniform(6, 20),
            "FlowIn": rng.uniform(15, 45),
            "HookSpeed": 0,
            "ROP": 0,
        }
    elif label == "划眼":
        params = {
            "WOB": rng.uniform(2, 20),
            "RPM": rng.uniform(40, 120),
            "SPP": rng.uniform(6, 18),
            "FlowIn": rng.uniform(15, 40),
            "HookSpeed": rng.choice([rng.uniform(-2, 2), 0]),
            "ROP": rng.uniform(0, 1.5),
        }
    elif label == "接单根":
        params = {
            "WOB": 0,
            "RPM": 0,
            "SPP": 0,
            "FlowIn": 0,
            "HookSpeed": 0,
            "ROP": 0,
        }
    else:  # 静止
        params = {
            "WOB": 0,
            "RPM": 0,
            "SPP": 0,
            "FlowIn": 0,
            "HookSpeed": 0,
            "ROP": 0,
        }
    # 加小幅噪声
    for k in params:
        if params[k] != 0 and isinstance(params[k], float):
            params[k] = round(params[k] + rng.uniform(-0.05, 0.05), 2)
    return label, params


def normal_output(label, params):
    reason_map = {
        "钻进": "钻压、转速、入口排量、泵压均有效，大钩速度接近零且存在机械钻速，符合正常钻进特征。",
        "起钻": "钻压、转速、排量、泵压均为零，大钩持续上行，机械钻速为零，符合起钻特征。",
        "下钻": "钻压、转速、排量、泵压均为零，大钩持续下行，机械钻速为零，符合下钻特征。",
        "循环": "钻压、转速、机械钻速均为零，但入口排量与泵压有效，大钩静止，属于循环洗井或泥浆循环。",
        "划眼": "存在较低钻压、有效转速与排量，机械钻速很低，通常用于修整井壁或划眼。",
        "接单根": "所有钻井参数均接近零，钻具静止，符合接单根（接立柱）短暂停钻状态。",
        "静止": "所有参数均接近零，无大钩运动，属于静止状态。",
    }
    advice_map = {
        "钻进": "维持当前参数，关注扭矩、摩阻与返出流量变化。",
        "起钻": "按起钻灌浆表及时灌浆，监测灌入量与起出钻具体积是否一致，防止抽吸导致溢流。",
        "下钻": "控制下放速度，防止激动压力；遇阻不得强压，应开泵循环并上提活动钻具。",
        "循环": "维持排量与泵压稳定，观察返出岩屑与泥浆性能，确保井眼清洁。",
        "划眼": "控制钻压与转速，保持循环，避免划眼时间过长造成井壁失稳。",
        "接单根": "快速完成接立柱，恢复循环后再下放钻进，关注停泵期间井口返出情况。",
        "静止": "保持井筒充满，定时观察井口液面与压力，防止静止沉降造成沉砂卡钻。",
    }
    return (
        f"当前工况为{label}。\n"
        f"依据：{reason_map[label]}\n"
        f"建议：{advice_map[label]}"
    )


# ---------------------------------------------------------------------------
# 复杂工况文本症状样本
# ---------------------------------------------------------------------------
KICK_SYMPTOMS = [
    "出口流量持续高于入口流量",
    "泥浆池体积增加",
    "立管压力下降",
    "关井后套压升高",
    "返出泥浆密度降低",
    "气测值异常升高",
    "钻进时钻速突然加快",
]
LOSS_SYMPTOMS = [
    "入口流量正常，出口流量下降",
    "泥浆池体积减少",
    "泵压下降",
    "井口返出断断续续",
    "接单根时灌浆量异常减少",
]
GAS_CUT_SYMPTOMS = [
    "返出泥浆中含有气泡",
    "泥浆密度降低",
    "气测全烃值升高",
    "出口流量略有增加",
]
STUCK_SYMPTOMS = [
    "大钩负荷明显高于正常悬重",
    "转盘扭矩增大",
    "钻具无法上提或下放",
    "泵压升高或波动",
    "活动钻具无效",
]
INSTABILITY_SYMPTOMS = [
    "井径扩大或缩径",
    "起下钻遇阻遇卡",
    "扭矩与摩阻持续升高",
    "岩屑返出量异常增多",
    "出现大块坍塌岩屑",
]


def pick_symptoms(rng, pool, min_n=2, max_n=4):
    n = rng.randint(min_n, max_n)
    return rng.sample(pool, n)


def generate_complex_case(rng: random.Random):
    label = rng.choice(RISK_LABELS)
    if label == "溢流风险":
        symptoms = pick_symptoms(rng, KICK_SYMPTOMS)
    elif label == "漏失风险":
        symptoms = pick_symptoms(rng, LOSS_SYMPTOMS)
    elif label == "气侵风险":
        symptoms = pick_symptoms(rng, GAS_CUT_SYMPTOMS)
    elif label == "卡钻风险":
        symptoms = pick_symptoms(rng, STUCK_SYMPTOMS)
    else:
        symptoms = pick_symptoms(rng, INSTABILITY_SYMPTOMS)
    return label, "；".join(symptoms) + "。"


def complex_output(label):
    outputs = {
        "溢流风险": (
            "存在溢流风险。典型证据包括：出口流量增加、泥浆池体积增加、立管压力下降、气测值升高等。\n"
            "建议：立即发出警报，停转盘、停泵，按《SY/T 6426 钻井井控技术规程》/ IADC WellSharp "
            "执行关井；记录关井立压与套压，准备压井作业，严禁强行起钻。"
        ),
        "漏失风险": (
            "存在漏失风险。典型证据包括：返出流量减少、泥浆池体积下降、泵压下降等。\n"
            "建议：降低排量与钻井液密度（在安全窗口内），确认漏速与漏失井段；根据漏失程度选择 "
            "随钻堵漏、凝胶堵漏或水泥堵漏，参考 API/Schlumberger 堵漏材料推荐作法。"
        ),
        "气侵风险": (
            "存在气侵风险。典型证据包括：返出泥浆含气泡、泥浆密度降低、气测值升高等。\n"
            "建议：加强脱气与泥浆加重，监测池体积变化；若伴随池体积增加，按溢流处理并准备关井。"
        ),
        "卡钻风险": (
            "存在卡钻风险。典型证据包括：悬重/扭矩异常、钻具活动受限、泵压升高等。\n"
            "建议：保持循环，判断卡钻类型（压差卡钻、键槽、井塌、沉砂等）；轻微卡钻可上下活动钻具、"
            "旋转并循环；严重时浸泡解卡剂或采取震击、套铣等措施。"
        ),
        "井壁失稳风险": (
            "存在井壁失稳风险。典型证据包括：井径异常、扭矩摩阻升高、返出大块坍塌岩屑等。\n"
            "建议：优化钻井液密度与抑制性，维持足够水化抑制与封堵能力；控制起下钻速度，"
            "减少压力激动，必要时调整井眼轨迹或下套管封隔。"
        ),
    }
    return outputs[label]


# ---------------------------------------------------------------------------
# 专家 QA 与报告生成
# ---------------------------------------------------------------------------
QA_BANK = [
    {
        "instruction": "什么是钻井过程中发生溢流的主要直接征兆？",
        "input": "",
        "output": (
            "主要直接征兆包括：1) 入口排量恒定情况下出口流量增加；2) 泥浆池（坑）体积异常增加；"
            "3) 停泵后井口仍有持续返出。依据 IADC WellSharp 与《SY/T 6426 钻井井控技术规程》，"
            "上述征兆具有较高确定性，应触发关井检查程序。"
        ),
    },
    {
        "instruction": "起钻时为什么要进行灌浆计量？",
        "input": "",
        "output": (
            "起钻时钻具从井筒中起出会排代出相应体积的钻井液，若不及时、足量灌浆，液柱压力下降，"
            "可能导致地层流体进入井筒，诱发抽吸溢流。依据《SY/T 6426》与 IADC WellSharp，"
            "必须按起钻灌浆表每起出一定数量的钻杆或立柱进行灌浆，并核对灌入量与起出钻具体积。"
        ),
    },
    {
        "instruction": "漏失事故按严重程度通常如何分级？",
        "input": "",
        "output": (
            "按 API/Schlumberger 现场作法，漏失通常分为：渗透性漏失（少量漏失）、部分漏失、"
            "完全漏失（失返）。水基泥浆 25–100 bbl/hr、油基泥浆 10–30 bbl/hr 常作为中度的经验阈值。"
            "处理原则是：先降低密度与排量，再加入堵漏材料（LCM）或打堵漏浆。"
        ),
    },
    {
        "instruction": "压差卡钻的典型特征与第一处理措施是什么？",
        "input": "",
        "output": (
            "压差卡钻典型特征：钻具在渗透层段静止后突然上提/下放困难，循环通常正常，"
            "且存在高过平衡压力。第一处理措施：保持最大安全排量循环以冲刷滤饼；"
            "上下活动钻具并施加扭矩；若无效，可泵入解卡油/解卡剂浸泡，必要时使用震击器。"
        ),
    },
    {
        "instruction": "井壁失稳的直接与间接指标有哪些？",
        "input": "",
        "output": (
            "直接指标：井径扩大或缩径、岩屑/掉块量异常、起钻后井底沉砂增多、水泥用量异常增加。\n"
            "间接指标：扭矩与摩阻升高、钻具振动加剧、键槽、测井响应差、环空摩阻增加等。"
            "（参考 Mohiuddin et al. 2001; Pasic et al. 2007 对井壁失稳指标的分类研究）"
        ),
    },
]


def format_report(label, params_or_symptoms, is_param=True):
    if is_param:
        return (
            f"【实时工况简报】\n传感器数据：{params_or_symptoms}\n"
            f"判定结果：当前工况为{label}。\n"
            f"说明：参数变化趋势符合正常作业区间，建议持续监测返出流量、泥浆池体积及井口压力。"
        )
    else:
        return (
            f"【风险简报】\n症状描述：{params_or_symptoms}\n"
            f"判定结果：{label}。\n"
            f"说明：已出现非正常现象，应根据《SY/T 6426》《GB/T 31033》及 IADC WellSharp 标准流程复核，"
            f"必要时立即关井或采取堵漏/解卡措施。"
        )


# ---------------------------------------------------------------------------
# 样本组装
# ---------------------------------------------------------------------------
TASKS = [
    "identify",    # 仅判断工况/风险
    "explain",     # 判断并解释
    "suggest",     # 判断并给出建议
    "report",      # 生成简报
]


def make_sample(rng: random.Random, kind="normal"):
    task = rng.choice(TASKS)
    if kind == "normal":
        label, params = generate_normal_params(rng)
        param_str = _param_str(params)
        if task == "identify":
            instruction = "根据以下实时钻井参数判断当前工况"
            output = f"当前工况为{label}。"
        elif task == "explain":
            instruction = "判断当前工况并说明依据"
            output = normal_output(label, params).split("\n建议")[0]
        elif task == "suggest":
            instruction = "判断当前工况并给出操作建议"
            output = normal_output(label, params)
        else:
            instruction = "根据参数生成实时工况简报"
            output = format_report(label, param_str, is_param=True)
        input_text = param_str
    else:
        label, symptoms = generate_complex_case(rng)
        if task == "identify":
            instruction = "根据以下描述判断是否存在复杂工况风险"
            output = f"{label}。"
        elif task == "explain":
            instruction = "判断是否存在风险并解释原因"
            output = complex_output(label).split("\n建议")[0]
        elif task == "suggest":
            instruction = "判断风险类型并给出处理建议"
            output = complex_output(label)
        else:
            instruction = "根据症状生成风险简报"
            output = format_report(label, symptoms, is_param=False)
        input_text = symptoms

    # 偶尔加入资料问答
    if rng.random() < 0.08:
        qa = rng.choice(QA_BANK)
        instruction = qa["instruction"]
        input_text = qa["input"]
        output = qa["output"]

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "system": SYSTEM_PROMPT,
    }


def generate_dataset(n_total, seed=SEED):
    rng = random.Random(seed)
    samples = []
    # 正常与复杂各占约一半，再在各类别间均衡
    for _ in range(n_total):
        kind = rng.choice(["normal", "complex"])
        samples.append(make_sample(rng, kind))
    return samples


def split_and_save(samples, out_dir: Path, train_size=TRAIN_SIZE):
    train = samples[:train_size]
    test = samples[train_size:]
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, data in [("drilling_train", train), ("drilling_test", test)]:
        path = out_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Saved {len(data)} samples to {path}")


if __name__ == "__main__":
    out_dir = Path(__file__).parent
    samples = generate_dataset(TRAIN_SIZE + TEST_SIZE, seed=SEED)
    split_and_save(samples, out_dir, train_size=TRAIN_SIZE)
