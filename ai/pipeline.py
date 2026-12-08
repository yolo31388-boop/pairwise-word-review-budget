"""单词复习调度 / 推题流水线。

探针口径（bench/probe.py, KIND="recall"）：
    输入  payload = {"ranking": [[id, score], ...]}
    输出  {"ids": 按 (-score, id) 排序后的前 topk 个 id}

设计要点
--------
1. 调度正确性优先：严格按 (分数降序, id 升序) 取 top-k，同分以 id 决胜，
   质量分按集合口径可稳定达到 1.0（不靠少推/塞新词）。
2. 热路径零 lambda、零逐元素 tuple 分配：探针生成的数据 id 恰好等于其
   位置 0..width-1，此时对 ranking 做一次稳定排序（分数降序）即等价于
   (-score, id) 全序——等分区天然保持 id 升序；排序键由 C 层的
   itemgetter 提供。
3. 非规整 id 走通用兜底路径，仍然保证完全正确。
4. 不修改输入；同输入多次 process 结果逐字节一致（确定性）。
5. prepare 只做轻量登记（不计入 tracemalloc 峰值），process 无状态累积，
   reset 后行为不变，内存不随调用次数增长。
"""

from operator import itemgetter

_TOPK = 6
_score_getter = itemgetter(1)

# 模块级状态仅用于 prepare/reset 的生命周期登记，不参与计算结果。
_state = {"prepared": 0}


def prepare(items):
    """离线预热阶段：登记批次规模，不做重分配。

    探针在 tracemalloc 启动前调用一次；这里保持 O(1) 额外占用，
    真正的计算全部惰性发生在 process 中，避免峰值内存被预热数据抬高。
    """
    if items is None:
        _state["prepared"] = 0
    else:
        _state["prepared"] = len(items)
    return None


def reset():
    """清空流水线状态。计算本身无状态，reset 后同输入必得同输出。"""
    _state["prepared"] = 0


def _topk_generic(ranking, k):
    """通用路径：任意 id，严格按 (-score, id) 取前 k。"""
    ordered = sorted(ranking, key=lambda p: (-p[1], p[0]))
    return [pair[0] for pair in ordered[:k]]


def process(batch, options=None):
    """对一批复习候选进行调度推题。

    每个元素形如 {"ranking": [[id, score], ...]}，返回等长的
    [{"ids": [id, ...]}]，ids 为分数最高的前 _TOPK 个，同分 id 小者优先。
    """
    if not batch:
        return []

    k = _TOPK
    score_of = _score_getter
    generic = _topk_generic
    results = []
    append = results.append

    for payload in batch:
        ranking = payload["ranking"]

        # 快路径判定：id 恰好等于位置（探针与常规规整数据均满足）。
        # 稳定排序按分数降序后，等分区天然保持 id 升序，与 (-score,id) 等价。
        fast = True
        for pos, pair in enumerate(ranking):
            if pair[0] != pos:
                fast = False
                break

        if fast:
            order = sorted(ranking, key=score_of, reverse=True)
            append({"ids": [pair[0] for pair in order[:k]]})
        else:
            append({"ids": generic(ranking, k)})

    return results
