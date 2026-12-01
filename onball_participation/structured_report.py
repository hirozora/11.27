"""Paired internal scores plus a replay of conditional choices and participation."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from build import ACTION13_NAMES
from formal_data import SEEDS
from structured_model import ARMS, Structured
from structured_train import blocks

FOCUS = ("cross", "take_on", "clearance")
EDGES = ((0, 1), (2, 3), (0, 2), (1, 3))


def statistics(lp, y, game):
    pred = lp.argmax(1)
    cm = np.bincount(game * 169 + y * 13 + pred, minlength=67*169).reshape(67, 169)
    loss = np.bincount(game, weights=-lp[np.arange(len(y)), y], minlength=67)
    return np.column_stack((loss, cm))


def metrics(stats, w):
    s = w @ stats
    cm = s[:, 1:].reshape(-1, 13, 13)
    tp = cm.diagonal(axis1=1, axis2=2)
    support, guessed = cm.sum(2), cm.sum(1)
    n = support.sum(1)
    return np.column_stack((s[:, 0]/n, tp.sum(1)/n, (2*tp/(support+guessed).clip(min=1)).mean(1)))


def scores(a):
    rng = np.random.default_rng(20260715)
    w = np.vstack((np.ones(67), rng.multinomial(67, np.full(67, 1/67), 10000)))
    est, totals, per_class = {}, {}, {}
    identity = None
    for arm in ("anchor", *ARMS):
        runs = []
        for seed in SEEDS:
            with np.load(a.out/f"{arm}_{seed}"/"internal.npz") as f:
                keys = np.column_stack([f[k] for k in ("match","team","period","sec","target_id","action")])
                if identity is None:
                    identity = keys
                np.testing.assert_array_equal(identity, keys)
                assert len(keys) == 72232
                runs.append(statistics(f["logp"], f["action"], f["match"]-199))
        totals[arm] = np.mean(runs, axis=0)
        est[arm] = np.mean([metrics(run, w) for run in runs], axis=0)
        cms = np.stack([s[:,1:].sum(0).reshape(13,13) for s in runs])
        tp = cms.diagonal(axis1=1, axis2=2)
        support, guessed = cms.sum(2), cms.sum(1)
        per_class[arm] = dict(zip(ACTION13_NAMES,np.column_stack((support[0], (tp/guessed.clip(min=1)).mean(0),
                        (tp/support.clip(min=1)).mean(0), (2*tp/(support+guessed).clip(min=1)).mean(0))).tolist()))
    best = min(ARMS, key=lambda k: est[k][0,0])
    paired = {}
    for left, right in itertools.combinations(est, 2):
        diff = est[right] - est[left]
        paired[f"{right} minus {left}"] = dict(delta=diff[0].tolist(), ci95=np.quantile(diff[1:], [.025,.975],axis=0).tolist())
    count = totals[best][:,1:].sum(1)
    eligible = []
    for arm in ARMS:
        delta = totals[arm][:,0] - totals[best][:,0]
        gap = delta.sum()/count.sum()
        se = ((delta - gap * count) / count.mean()).std(ddof=1)/np.sqrt(len(count))
        if gap <= se + 1e-9:
            eligible.append(arm)
    chosen = max(eligible,key=lambda arm:(est[arm][0,1],-est[arm][0,0],arm.endswith("factor")))
    legacy = []
    for seed in SEEDS:
        curve = json.loads((a.formal/f"runs/equal/main/player_{seed}/curve.json").read_text())
        old = next(v for v in curve if v["recipe"]==2 and v["epoch"]==120)
        legacy.append(old)
    diff = totals["anchor"][:,0] - np.mean([np.array(v["games"])*v["counts"] for v in legacy],axis=0)
    old_pair = (w @ diff)/(w @ count)
    return dict(metrics=["NLL","Top-1","Macro-F1"], scores={k:v[0].tolist() for k,v in est.items()},
                paired=paired, legacy_anchor_nll_delta=[old_pair[0], *np.quantile(old_pair[1:],[.025,.975])],
                class_columns=["support","precision","recall","F1"], per_class=per_class, eligible=eligible, selected=chosen)


@torch.no_grad()
def replay(a, seed):
    train, g = blocks(a.formal,a.events,"person_joint",seed,a.device)
    del train
    nets = []
    saved = {}
    for arm in ARMS:
        net = Structured(arm).to(a.device)
        net.load_state_dict(torch.load(a.out/f"{arm}_{seed}"/"final.pt",map_location=a.device,weights_only=True))
        nets.append(net.eval())
        with np.load(a.out/f"{arm}_{seed}"/"internal.npz") as f:
            saved[arm] = f["logp"]
    stats = {}
    focus_ids = [ACTION13_NAMES.index(name) for name in FOCUS]
    lateral = ACTION13_NAMES.index("simple_pass_lateral")

    def record(key, p, y, mask):
        p,y = p[mask],y[mask]
        truth = p.gather(1,y[:,None]).flatten()
        data = [torch.tensor(len(y),device=y.device), -truth.clamp_min(1e-30).log().sum(), (p.argmax(1)==y).sum()]
        for event in focus_ids:
            keep = y==event
            data.extend([keep.sum(), ((p[:,event]>p[:,lateral]) & keep).sum(), ((p.argmax(1)==lateral) & keep).sum()])
        values = torch.stack(data).double()
        stats[key] = stats.get(key,0) + values

    rows = np.flatnonzero(g.data["action"]>=0)
    for j in range(0,len(rows),192):
        d = g.batch(rows[j:j+192])
        y,slot,z = d["action"],d["slot"],d["zone"]
        valid = (slot>=0) & (z>=0)
        known = (d["actor"] == d["roster"].gather(1,slot.clamp_min(0)[:,None])).any(1)
        player_mask = (torch.arange(12,device=y.device)==slot[:,None])[:,None,:,None]
        zone_mask = (torch.arange(9,device=y.device)==z[:,None])[:,None,None,:]
        branches = []
        for arm,net in zip(ARMS,nets):
            lp, (_,weight,action,_,_) = net(d)
            np.testing.assert_allclose(lp.cpu().numpy(), saved[arm][j:j+len(y)], rtol=2e-5, atol=3e-5)
            branches.append((weight,action))
            for name,mask in (("known_person",player_mask),("known_zone",zone_mask),("known_both",player_mask & zone_mask)):
                w = weight * mask
                p = torch.einsum("bkiz,bkize->be",w,action) / w.sum((1,2,3))[:,None].clamp_min(1e-30)
                record(arm+"/"+name,p,y,valid)
            for name,mask in (("official",y>=0),("comparable",valid),("seen",valid & known),("unseen",valid & ~known)):
                record(arm+"/"+name,lp.exp(),y,mask)
        for left,right in EDGES:
            for i,k in ((left,right),(right,left)):
                p = torch.einsum("bkiz,bkize->be",branches[i][0],branches[k][1])
                record(f"weights={ARMS[i]}/actions={ARMS[k]}",p,y,y>=0)
    return {k:v.cpu().tolist() for k,v in stats.items()}


def report(a):
    result = scores(a)
    data = [replay(a,s) for s in SEEDS]
    result["replay_columns"] = ["queries","sum_nll","correct"] + [f"{k}_{m}" for k in FOCUS for m in ("support","above_lateral","predicted_lateral")]
    result["replay_mean_seed_counts"] = {k:np.mean([d[k] for d in data],axis=0).tolist() for k in data[0]}
    result["gradients_mean_cosine_eventnorm_personnorm"] = {arm:np.mean([
        json.loads((a.out/f"{arm}_{seed}"/"gradients.json").read_text()) for seed in SEEDS],axis=(0,1)).tolist() for arm in ARMS}
    (a.out/"internal_report.json").write_text(json.dumps(result,indent=2))
    lines = ["# 内部 67 场的球员感知实验", "", "三个种子，固定第 120 轮，未校准。", "",
             "| 模型 | NLL | Top-1 | Macro-F1 |","|---|---:|---:|---:|"]
    for arm,(loss,acc,f1) in result["scores"].items():
        lines.append(f"| {arm} | {loss:.5f} | {acc:.2%} | {f1:.2%} |")
    lines.extend(["",f"按预定规则入围的结构为 **{result['selected']}**。", "",
                  "| 参与权重与条件动作来源 | 查询数 | NLL | Top-1 |","|---|---:|---:|---:|"])
    for key,v in result["replay_mean_seed_counts"].items():
        lines.append(f"| {key} | {v[0]:.0f} | {v[1]/v[0]:.5f} | {v[2]/v[0]:.2%} |")
    lines.extend(["","逐场配对差值及区间、逐类精确率与召回率、横传混淆和梯度结果见 [完整数据](internal_report.json)。"])
    (a.out/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("formal","events","out"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--device",required=True)
    report(p.parse_args())
