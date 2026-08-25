#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 老板炒人模拟器 —— 如果你的老板换成 AI,你能活多久?

真实锚点(2026-08-15《时代》报道):
  AI 研究公司 Andon Labs 让 Anthropic 的 Claude 当旧金山零售店 Andon Market
  的店长(AI 老板代号 Luna),给它 10 万美元预算、一张公司信用卡,以及监控、
  网络、电话权限。它管理着持有真实雇佣合同的人类员工。上月它开除了首名
  员工——该员工在 23 个班次中迟到 17 次。这是全球首例"AI 决定解雇人类"。

但报道里最关键的一句被大多数转载漏掉了:
  Claude 一开始**没有发现**。它工作记忆有限,自己起草的员工手册一度从记忆里
  "消失",因此没能及时察觉迟到模式。是 Andon Labs 的一名员工要求它找回并
  重读那份手册之后,它才注意到这名员工反复迟到。

  → AI 老板不会记仇。它只是会调档案。
  → 它的"宽容"不是宽容,是**没有被查询**。

这个模拟器就是把这件事做成可以算的模型:
  ① 规则化 AI 管理者:四维扣分(考勤/交付/沟通/合规),完全可解释,零情绪;
     但带**上下文窗口**——只对还留在工作记忆里的事件打分,旧事件会掉出去;
     员工手册本身也可能丢失(丢失期间它根本不打分)。
  ② 审计事件:每月以一定概率被人类提醒"去把手册和档案翻出来看看"。
     一旦触发,过去一整年一次性重新结算。
  ③ 人类管理者对照组:记性连续,但有人情衰减(旧事逐月变轻)、印象分缓冲、
     开除前通常先谈话警告。
  ④ 蒙特卡洛跑一万遍 12 个月,输出两条概率曲线和"最先扣光的那一维"。

它不预测你的真实工作,它回答一个结构问题:
**当管理者从"会忘事的人"换成"会调档案的机器",风险到底转移到了哪里。**

用法:
  python3 boss.py 模拟 --late 2 --overdue 1 --silent 3 --impression 60
  python3 boss.py 复现              # 复现 Andon Market 那名员工
  python3 boss.py 对照              # 有人提醒 vs 没人提醒 的对照实验
  python3 boss.py 法条              # 劳动合同法39条:哪几条机器判得了
"""
import argparse
import json
import math
import random
from collections import deque

VERSION = "1.0"

# ══════════════════════════════════════════════════════════════
# 一、扣分表(即"员工手册"——AI 老板会把它写进记忆,也可能把它弄丢)
#    (事件名, 维度, 单次扣分, 人话)
# ══════════════════════════════════════════════════════════════
RULES = [
    ("迟到",        "考勤",  6, "单次很轻,但它会累加,而且永远留在打卡记录里"),
    ("旷工/缺勤",   "考勤", 25, "法定可直接解除的情形之一,机器判定零难度"),
    ("交付逾期",    "交付", 10, "有工单系统的公司,这一维是机器最准的一维"),
    ("未同步/失联", "沟通",  4, "已读不回、日报断更——人类老板常忽略,机器全记"),
    ("合规事件",    "合规", 40, "报销、数据、竞业、保密——一次就可能到线"),
]
DIMS = ["考勤", "交付", "沟通", "合规"]
DIM_START = 100.0
RULE_BY_NAME = {r[0]: r for r in RULES}

# ══════════════════════════════════════════════════════════════
# 二、模型参数(全部可调,默认值来自对报道细节的保守估计)
# ══════════════════════════════════════════════════════════════
DEFAULTS = dict(
    ctx_events=24,      # AI 工作记忆能装下的事件条数,更早的掉出上下文
    manual_loss=0.15,   # 每月员工手册从记忆中丢失的概率(丢失期间不打分)
    manual_back=0.25,   # 自行找回手册的概率
    audit_p=0.08,       # 每月被人类提醒"去把档案翻出来"的概率 ← 本模型的主角
    human_halflife=3.0, # 人类老板的人情衰减半衰期(月)
    human_warn=2,       # 人类老板开除前一般先给几次警告
)


def poisson(lam, rng):
    """标准库版泊松采样(Knuth),避免依赖 numpy。"""
    if lam <= 0:
        return 0
    if lam < 30:
        L, k, p = math.exp(-lam), 0, 1.0
        while True:
            k += 1
            p *= rng.random()
            if p <= L:
                return k - 1
    return max(0, int(rng.gauss(lam, math.sqrt(lam)) + 0.5))


def month_events(rates, rng):
    """按用户给的月频率抽这个月实际发生的事件。"""
    ev = []
    for name, lam in rates.items():
        for _ in range(poisson(lam, rng)):
            ev.append(name)
    rng.shuffle(ev)
    return ev


def score(events):
    """把一串事件按手册结算成四维分数。完全可解释,没有黑箱。"""
    d = {k: DIM_START for k in DIMS}
    for e in events:
        name, dim, pts, _ = RULE_BY_NAME[e]
        d[dim] -= pts
    return d


def run_once(rates, months, p, rng):
    """跑一个人的 12 个月。返回 (AI结局, 人类结局)。

    结局 = (是否被开除, 第几个月, 触发维度, 是否由审计触发)
    """
    history = []                       # 完整档案(HR 系统里永远都在)
    ctx = deque(maxlen=p["ctx_events"])  # AI 的工作记忆
    manual = True                      # 员工手册此刻在不在记忆里
    ai_out = (False, None, None, False)
    hu_out = (False, None, None, False)
    warns = 0

    for m in range(1, months + 1):
        ev = month_events(rates, rng)
        for e in ev:
            history.append((m, e))
            ctx.append(e)

        # ── 手册的丢失与找回(报道里真实发生过的那一步) ──
        if manual:
            if rng.random() < p["manual_loss"]:
                manual = False
        else:
            if rng.random() < p["manual_back"]:
                manual = True

        # ── AI 老板 ──
        if not ai_out[0]:
            audited = rng.random() < p["audit_p"]
            if audited:
                manual = True                       # 被提醒 → 手册找回
                d = score([e for _, e in history])  # 全量档案一次性结算
            elif manual:
                d = score(list(ctx))                # 只看还在上下文里的
            else:
                d = None                            # 手册丢了,它压根没打分
            if d:
                bad = [k for k in DIMS if d[k] <= 0]
                if bad:
                    ai_out = (True, m, min(bad, key=lambda k: d[k]), audited)

        # ── 人类老板对照组 ──
        if not hu_out[0]:
            d = {k: DIM_START for k in DIMS}
            for em, e in history:
                _, dim, pts, _ = RULE_BY_NAME[e]
                age = m - em
                d[dim] -= pts * (0.5 ** (age / p["human_halflife"]))  # 人情衰减
            d = {k: v + p["tolerance"] for k, v in d.items()}          # 印象分缓冲
            if any(d[k] < 30 for k in DIMS):
                warns += 1
            bad = [k for k in DIMS if d[k] <= 0]
            if bad:
                worst = min(bad, key=lambda k: d[k])
                if worst == "合规" or warns >= p["human_warn"]:
                    hu_out = (True, m, worst, False)

    return ai_out, hu_out


def simulate(rates, months, runs, p, seed=42):
    rng = random.Random(seed)
    ai_fired = hu_fired = by_audit = 0
    ai_month, hu_month = [], []
    ai_dim = {k: 0 for k in DIMS}
    for _ in range(runs):
        a, h = run_once(rates, months, p, rng)
        if a[0]:
            ai_fired += 1
            ai_month.append(a[1])
            ai_dim[a[2]] += 1
            if a[3]:
                by_audit += 1
        if h[0]:
            hu_fired += 1
            hu_month.append(h[1])
    med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)
    return dict(
        runs=runs, months=months,
        ai_p=ai_fired / runs, hu_p=hu_fired / runs,
        ai_median_month=med(ai_month), hu_median_month=med(hu_month),
        audit_share=(by_audit / ai_fired if ai_fired else 0.0),
        ai_dim={k: (v / ai_fired if ai_fired else 0.0) for k, v in ai_dim.items()},
        expected_events={k: v * months for k, v in rates.items() if v > 0},
    )


def bar(x, width=28):
    n = int(round(x * width))
    return "█" * n + "·" * (width - n)


def report(r, rates, p):
    print()
    print("╔" + "═" * 58 + "╗")
    print("║   AI 老板炒人模拟器 ·  {:>2} 个月 × {:>5} 遍{:<20}║".format(
        r["months"], r["runs"], ""))
    print("╚" + "═" * 58 + "╝")
    print(f"\n  你这一年预计会攒下的档案条目({r['months']} 个月):")
    tot = 0
    for k, v in sorted(r["expected_events"].items(), key=lambda x: -x[1]):
        print(f"     {k:<12} 约 {v:.0f} 次")
        tot += v
    print(f"     {'合计':<12} 约 {tot:.0f} 条 —— 其中 AI 的工作记忆同时只装得下 {p['ctx_events']} 条")

    print("\n  ── 被开除概率 ──")
    print(f"     🤖 AI 老板   {r['ai_p']*100:5.1f}%  {bar(r['ai_p'])}")
    print(f"     🧑 人类老板  {r['hu_p']*100:5.1f}%  {bar(r['hu_p'])}")
    if r["ai_median_month"]:
        print(f"\n     AI 若开除你,中位数发生在第 {r['ai_median_month']} 个月")
    if r["hu_median_month"]:
        print(f"     人类若开除你,中位数发生在第 {r['hu_median_month']} 个月")

    if r["ai_p"] > 0:
        print(f"\n  ── 关键一行 ──")
        print(f"     AI 的开除里,有 {r['audit_share']*100:.0f}% 是在「有人让它去翻档案」的那个月发生的。")
        print("     不是它一直盯着你。是那一天,它把过去一整年一次性读完了。")

    if r["ai_p"] > 0:
        print("\n  ── 你最先被扣光的是哪一维 ──")
        for k, v in sorted(r["ai_dim"].items(), key=lambda x: -x[1]):
            if v > 0:
                print(f"     {k:<6} {v*100:5.1f}%  {bar(v, 20)}")

    d = r["ai_p"] - r["hu_p"]
    print("\n  ── 结论 ──")
    if d > 0.05:
        print("     换成 AI 老板,你更危险。你的问题是**可量化、可留痕**的那一类,")
        print("     人情衰减救不了你,而机器不会因为你昨天加班就把上个月的账划掉。")
    elif d < -0.05:
        print("     换成 AI 老板,你反而更安全——但这是个陷阱式的安全。")
        print("     它没开除你,不是因为它宽容,是因为**没人让它去查**。")
        print("     人类老板的宽容是持续的;AI 的宽容是一次查询就能撤销的。")
    else:
        print("     两边差不多。但性质完全不同:人类是慢慢忍到爆,AI 是某一天一次性结算。")
    print("\n  ⚠️  这是一个结构模拟器,不是对你真实工作表现的预测,也不构成任何法律意见。\n")


# ══════════════════════════════════════════════════════════════
# 三、劳动合同法第 39 条:哪几条机器判得了
# ══════════════════════════════════════════════════════════════
LAW_39 = [
    ("(一) 试用期间被证明不符合录用条件",
     "半自动", "考核指标能算,'录用条件'的解释权仍在人"),
    ("(二) 严重违反用人单位的规章制度",
     "可机器判定", "只要制度把'严重'写成了数字(如迟到累计 N 次),机器判得比人准"),
    ("(三) 严重失职,营私舞弊,给用人单位造成重大损害",
     "不可", "'重大损害'需要举证和裁量,机器给不出"),
    ("(四) 与其他单位建立劳动关系,对工作造成严重影响",
     "半自动", "社保/个税多缴记录可查,'严重影响'仍需人判"),
    ("(五) 以欺诈、胁迫手段使合同无效",
     "不可", "属于意思表示瑕疵,只能由人和法院认定"),
    ("(六) 被依法追究刑事责任",
     "可机器判定", "有生效裁判文书,事实清楚"),
]


def print_law():
    print("\n══ 《劳动合同法》第 39 条:用人单位可以立即解除的六种情形 ══")
    print("   (对照:AI 管理者到底能自动判定哪几条)\n")
    for txt, cap, why in LAW_39:
        mark = {"可机器判定": "🤖 可自动判定", "半自动": "⚖️  半自动", "不可": "🧑 必须由人判"}[cap]
        print(f"  {txt}\n     {mark} —— {why}\n")
    print("  一句话:能被机器判的,恰恰是**规章制度写得最细**的那家公司。")
    print("  所以'制度越量化 → 越容易被自动执行'。这不是 AI 的问题,是制度的问题。")
    print("  另:第 40/41 条(不胜任、客观情况变化、经济性裁员)需提前 30 日通知或代通知金,")
    print("  且不能由任何'系统'自动完成——真出事,认的是公司,不是模型。\n")


def build_params(args):
    p = dict(DEFAULTS)
    if getattr(args, "audit", None) is not None:
        p["audit_p"] = args.audit
    if getattr(args, "ctx", None) is not None:
        p["ctx_events"] = args.ctx
    p["tolerance"] = getattr(args, "impression", 50) / 100.0 * 20.0
    return p


def build_rates(args):
    return {
        "迟到": args.late, "旷工/缺勤": args.absent,
        "交付逾期": args.overdue, "未同步/失联": args.silent,
        "合规事件": args.violation,
    }


def main():
    ap = argparse.ArgumentParser(description="AI 老板炒人模拟器")
    ap.add_argument("cmd", choices=["模拟", "复现", "对照", "法条", "手册"])
    ap.add_argument("--late", type=float, default=2.0, help="每月迟到次数")
    ap.add_argument("--absent", type=float, default=0.0, help="每月旷工/缺勤次数")
    ap.add_argument("--overdue", type=float, default=0.5, help="每月交付逾期次数")
    ap.add_argument("--silent", type=float, default=2.0, help="每月未同步/失联次数")
    ap.add_argument("--violation", type=float, default=0.0, help="每月合规事件次数")
    ap.add_argument("--impression", type=float, default=50, help="人类老板对你的印象分 0-100")
    ap.add_argument("--audit", type=float, default=None, help="每月被提醒去翻档案的概率")
    ap.add_argument("--ctx", type=int, default=None, help="AI 工作记忆能装下的事件条数")
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--runs", type=int, default=10000)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.cmd == "法条":
        return print_law()
    if args.cmd == "手册":
        print("\n══ 员工手册(AI 老板的扣分表,四维各 100 分,扣到 0 触发解雇建议) ══\n")
        for name, dim, pts, why in RULES:
            print(f"  {name:<12} [{dim}] -{pts:<3} {why}")
        print("\n  这份手册本身也是会从模型记忆里掉出去的东西。掉了,它就不打分。\n")
        return

    if args.cmd == "复现":
        # Andon Market 那名员工:23 个班次迟到 17 次 ≈ 每月 15 次(按月 20 班次折算)
        print("\n【复现】Andon Market 首名被 AI 开除的员工:23 个班次迟到 17 次")
        print("        按每月 20 个班次折算 → 迟到率 0.74/班 ≈ 14.8 次/月\n")
        rates = {"迟到": 14.8, "旷工/缺勤": 0.0, "交付逾期": 0.0,
                 "未同步/失联": 0.0, "合规事件": 0.0}
        args.impression = 50
        p = build_params(args)
        r = simulate(rates, 12, args.runs, p)
        report(r, rates, p)
        print("  注:真实案例里,AI 直到有人让它重读手册才发现。本模型把这一步")
        print("     参数化为 audit_p,默认 8%/月。想看没人提醒会怎样,跑 `对照`。\n")
        return

    if args.cmd == "对照":
        rates = build_rates(args)
        print("\n══ 对照实验:同一个人,唯一的区别是「有没有人提醒 AI 去翻档案」 ══\n")
        print(f"   {'每月被提醒概率':<16}{'被AI开除概率':<14}{'其中由审计触发'}")
        print("   " + "─" * 48)
        for ap_ in [0.0, 0.02, 0.05, 0.08, 0.15, 0.30, 1.0]:
            p = build_params(args)
            p["audit_p"] = ap_
            r = simulate(rates, args.months, args.runs, p)
            tag = "  ← 从不查档案" if ap_ == 0 else ("  ← 每月都查" if ap_ == 1 else "")
            print(f"   {ap_*100:>6.0f}%{'':<10}{r['ai_p']*100:>7.1f}%{'':<6}{r['audit_share']*100:>6.0f}%{tag}")
        print("\n   同一个员工,同样的行为,同一个模型。")
        print("   决定他去留的不是他做了什么,是**有没有人想起来让 AI 去查**。\n")
        return

    rates = build_rates(args)
    p = build_params(args)
    r = simulate(rates, args.months, args.runs, p)
    if args.json:
        print(json.dumps(r, ensure_ascii=False, indent=2))
    else:
        report(r, rates, p)


if __name__ == "__main__":
    main()
