import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
import json
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================
DB_DSN = "postgres://postgres:skulblaka3011@localhost:5432/photo_search?sslmode=disable"
TABLE, ID_COL, VEC_COL = "files", "id", "embedding"   # <- edit to your schema

TREE_PATH = Path("cluster_tree.npz")
KNN_CACHE = Path("knn_cache.npz")
REBUILD = False                 # True = ignore saved tree and rebuild

K = 20                          # neighbours per image
BURST_THRESH = 0.99             # cosine similarity that links two frames
PCA_DIMS = 50                   # None to skip
MIN_CLUSTER_SIZE = 30           # counted in bursts
MIN_SAMPLES = 10


# ============================================================
# TREE DATA STRUCTURE (saveable / loadable)
# ============================================================
class ClusterTree:
    FIELDS = ("parent", "depth", "tout", "rep_burst",
              "burst_node", "burst_flat", "burst_size", "burst_rep_img",
              "image_ids", "image_burst", "mem_order", "mem_offset", "vecs")

    def __init__(self, **a):
        for k in self.FIELDS:
            setattr(self, k, a[k])
        N = len(self.parent)
        self._kids = [[] for _ in range(N)]
        for v in range(1, N):
            self._kids[int(self.parent[v])].append(v)
        self._leaf = np.array([not k for k in self._kids])
        self._border = np.argsort(self.burst_node, kind="stable")   # bursts sorted by node
        self._snodes = self.burst_node[self._border]
        nodes = np.arange(N)
        self._lo = np.searchsorted(self._snodes, nodes, "left")
        self._hi = np.searchsorted(self._snodes, self.tout, "right")  # subtree = id range
        self._csum = np.concatenate([[0], np.cumsum(self.burst_size[self._border])])

    # ---- persistence ----
    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.FIELDS})

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(**{k: z[k] for k in cls.FIELDS})

    # ---- structure ----
    def __len__(self):
        return len(self.parent)

    def children(self, v):
        return self._kids[v]

    def is_leaf(self, v):
        return bool(self._leaf[v])

    def ancestors(self, v):
        out = []
        while v != 0:
            v = int(self.parent[v])
            out.append(v)
        return out

    def leaves(self, under=0):
        r = np.arange(under, self.tout[under] + 1)
        return r[self._leaf[r]].tolist()

    # ---- contents ----
    def bursts_under(self, v):
        return self._border[self._lo[v]:self._hi[v]]

    def bursts_own(self, v):
        lo = np.searchsorted(self._snodes, v, "left")
        hi = np.searchsorted(self._snodes, v, "right")
        return self._border[lo:hi]

    def n_bursts(self, v):
        return int(self._hi[v] - self._lo[v])

    def n_images(self, v):
        return int(self._csum[self._hi[v]] - self._csum[self._lo[v]])

    def burst_images(self, b):
        """All duplicate frames of burst b (most central frame first)."""
        return self.image_ids[self.mem_order[self.mem_offset[b]:self.mem_offset[b + 1]]]

    def images_under(self, v):
        parts = [self.burst_images(b) for b in self.bursts_under(v)]
        return np.concatenate(parts) if parts else np.empty(0, dtype=str)

    def rep_image(self, v):
        return str(self.image_ids[self.burst_rep_img[self.rep_burst[v]]])

    def locate(self, image_id):
        """image id -> (burst, deepest node)"""
        if not hasattr(self, "_img_index"):
            self._img_index = {s: i for i, s in enumerate(self.image_ids.tolist())}
        b = int(self.image_burst[self._img_index[image_id]])
        return b, int(self.burst_node[b])

    def info(self, v):
        return {"node": int(v),
                "parent": int(self.parent[v]) if v else None,
                "depth": int(self.depth[v]),
                "children": len(self._kids[v]),
                "bursts": self.n_bursts(v),
                "images": self.n_images(v),
                "rep_image": self.rep_image(v)}

    # ---- BFS-style upward scan ----
    def scan(self, v, up=2):
        """Level 0: leaves under v. Each further level goes one parent up and
        reports the leaves newly reached there (siblings/cousins)."""
        seen, out, cur = set(), [], v
        for level in range(up + 1):
            new = [l for l in self.leaves(cur) if l not in seen]
            seen.update(new)
            out.append({**self.info(cur), "level": level, "new_leaves": new})
            if cur == 0:
                break
            cur = int(self.parent[cur])
        return out

    def show(self, max_depth=3):
        stack = [0]
        while stack:
            v = stack.pop()
            d = int(self.depth[v])
            if d > max_depth:
                continue
            print("  " * d + f"n{v}  bursts={self.n_bursts(v)}  images={self.n_images(v)}"
                  f"  rep={self.rep_image(v)}{'  [leaf]' if self.is_leaf(v) else ''}")
            stack.extend(reversed(self._kids[v]))

    def export_html(self, jpeg_dir, path="cluster_viewer.html"):
        
        ids, N = self.image_ids, len(self)
        nodes = np.arange(N)
        olo = np.searchsorted(self._snodes, nodes, "left")
        ohi = np.searchsorted(self._snodes, nodes, "right")
        data = {
            "base": Path(jpeg_dir).resolve().as_uri() + "/",
            "parent": self.parent.tolist(),
            "tout": self.tout.tolist(),
            "kids": [list(map(int, k)) for k in self._kids],
            "lo": self._lo.tolist(), "hi": self._hi.tolist(),
            "olo": olo.tolist(), "ohi": ohi.tolist(),
            "ni": [self.n_images(v) for v in range(N)],
            "rep": [str(ids[self.burst_rep_img[self.rep_burst[v]]]) for v in range(N)],
            "border": self._border.tolist(),
            "brep": ids[self.burst_rep_img].tolist(),
            "bsize": self.burst_size.tolist(),
            "bnode": self.burst_node.tolist(),
            "bflat": self.burst_flat.tolist(),
            "boff": self.mem_offset.tolist(),
            "flat": ids[self.mem_order].tolist(),
        }
        html = VIEWER_HTML.replace("__DATA__", json.dumps(data, separators=(",", ":")))
        Path(path).write_text(html, encoding="utf-8")
        print("Wrote", Path(path).resolve(), f"({Path(path).stat().st_size / 1e6:.1f} MB)")


# ============================================================
# BUILD PIPELINE
# ============================================================
def parse_vec(v):
    if hasattr(v, "to_numpy"):                         # pgvector Vector object
        return v.to_numpy().astype(np.float32, copy=False)
    if hasattr(v, "to_list"):                          # older pgvector versions
        return np.asarray(v.to_list(), dtype=np.float32)
    if isinstance(v, str):                             # text like "[0.1,0.2,...]"
        return np.fromstring(v.strip("[]{}"), sep=",", dtype=np.float32)
    if isinstance(v, (bytes, bytearray, memoryview)):  # raw float32 bytes
        return np.frombuffer(v, dtype=np.float32)
    return np.asarray(v, dtype=np.float32)     

def load_embeddings():
    import psycopg

    with psycopg.connect(DB_DSN) as conn:
        try:
            from pgvector.psycopg import register_vector
            register_vector(conn)
        except Exception:
            pass                                   # fine if column is float[] / text

        n = conn.execute(
            f"SELECT count(*) FROM {TABLE} WHERE {VEC_COL} IS NOT NULL"
        ).fetchone()[0]

        ids, V, i = [], None, 0
        with conn.cursor(name="emb_stream") as cur:        # server-side cursor
            cur.itersize = 20000                           # rows fetched per round trip
            cur.execute(
                f"SELECT {ID_COL}::text, {VEC_COL} FROM {TABLE} "
                f"WHERE {VEC_COL} IS NOT NULL ORDER BY {ID_COL}"
            )
            for fid, vec in cur:
                if i >= n:                                 # rows added mid-load
                    break
                v = parse_vec(vec)
                if V is None:
                    V = np.empty((n, len(v)), np.float32)
                V[i] = v
                ids.append(fid)
                i += 1

    print(f"Loaded {i} embeddings x {V.shape[1]} from DB")
    return np.array(ids, dtype=str), V[:i]


def knn(V, ids):
    sig = hashlib.md5("\n".join(ids.tolist()).encode()).hexdigest()
    if KNN_CACHE.exists():
        c = np.load(KNN_CACHE)
        if str(c["sig"]) == sig and c["idx"].shape[1] == K:
            print("Loaded cached kNN")
            return c["idx"], c["sim"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Computing kNN on", dev)
    n = len(V)
    X = torch.from_numpy(V).to(dev)
    X = X.half() if dev == "cuda" else X
    idx = np.empty((n, K), np.int32)
    sim_out = np.empty((n, K), np.float32)
    CH = 2048
    with torch.no_grad():
        for s in range(0, n, CH):
            sim = (X[s:s + CH] @ X.T).float()
            r = torch.arange(sim.shape[0], device=sim.device)
            sim[r, r + s] = -1
            v, i = sim.topk(K, dim=1)
            idx[s:s + CH] = i.cpu().numpy()
            sim_out[s:s + CH] = v.cpu().numpy()
    np.savez(KNN_CACHE, idx=idx, sim=sim_out, sig=sig)
    return idx, sim_out


def build_tree():
    import hdbscan
    from sklearn.decomposition import PCA

    # ---- 1. embeddings from DB, cleaned + L2 normalised ----
    ids, V = load_embeddings()
    norms = np.linalg.norm(V, axis=1)
    ok = np.isfinite(V).all(axis=1) & (norms > 0)
    ids, V, norms = ids[ok], V[ok], norms[ok]
    V /= norms[:, None]
    n = len(V)

    # ---- 2. bursts: connected components over near-duplicate links ----
    nbr_idx, nbr_sim = knn(V, ids)
    mask = nbr_sim >= BURST_THRESH
    rows = np.repeat(np.arange(n), K)[mask.ravel()]
    cols = nbr_idx.ravel()[mask.ravel()]
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    m = int(labels.max()) + 1
    sizes = np.bincount(labels, minlength=m)

    M = csr_matrix((np.ones(n, np.float32), (labels, np.arange(n))), shape=(m, n))
    cent = M @ V
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    s = np.einsum("ij,ij->i", V, cent[labels])
    mem_order = np.lexsort((-s, labels))            # grouped by burst, most central first
    mem_offset = np.concatenate([[0], np.cumsum(sizes)])
    burst_rep_img = mem_order[mem_offset[:-1]]

    # ---- 3. centre (+PCA) the burst centroids ----
    R = cent - cent.mean(axis=0)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    if PCA_DIMS:
        R = PCA(PCA_DIMS, random_state=42).fit_transform(R).astype(np.float32)
        R /= np.linalg.norm(R, axis=1, keepdims=True)
    print(f"\nHDBSCAN input: {R.shape[0]} bursts x {R.shape[1]} dims (from {n} images)")

    # ---- 4. HDBSCAN ----
    cl = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE, min_samples=MIN_SAMPLES,
                         metric="euclidean", core_dist_n_jobs=-1)
    flat = cl.fit_predict(R).astype(np.int32)
    print("Flat clusters:", len(set(flat.tolist()) - {-1}),
          "| noise bursts:", int((flat == -1).sum()))

    t = cl.condensed_tree_.to_pandas()
    pr, cr = t[t["child"] < m], t[t["child"] >= m]
    deepest = np.empty(m, np.int64)
    deepest[pr["child"].to_numpy()] = pr["parent"].to_numpy()
    kids_old = {int(p): [int(c) for c in grp] for p, grp in cr.groupby("parent")["child"]}
    ROOT = m

    # subtree burst counts (to order children largest-first)
    u, c = np.unique(deepest, return_counts=True)
    cnt = dict(zip(u.tolist(), c.tolist()))
    order, stack = [], [ROOT]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(kids_old.get(v, []))
    for v in reversed(order):
        cnt[v] = cnt.get(v, 0) + sum(cnt.get(k, 0) for k in kids_old.get(v, []))

    # ---- 5. renumber nodes in DFS preorder (subtree = contiguous id range) ----
    pre, stack = [], [ROOT]
    while stack:
        v = stack.pop()
        pre.append(v)
        stack.extend(sorted(kids_old.get(v, []), key=lambda k: cnt.get(k, 0)))
    new = {v: i for i, v in enumerate(pre)}
    N = len(pre)
    par_old = {k: p for p, ks in kids_old.items() for k in ks}
    parent = np.zeros(N, np.int32)
    depth = np.zeros(N, np.int32)
    for i, v in enumerate(pre[1:], start=1):
        parent[i] = new[par_old[v]]
        depth[i] = depth[parent[i]] + 1
    nn = np.ones(N, np.int64)
    for i in range(N - 1, 0, -1):
        nn[parent[i]] += nn[i]
    tout = (np.arange(N) + nn - 1).astype(np.int32)
    burst_node = np.array([new[int(d)] for d in deepest], dtype=np.int32)

    tree = ClusterTree(
        parent=parent, depth=depth, tout=tout,
        rep_burst=np.zeros(N, np.int32),
        burst_node=burst_node, burst_flat=flat,
        burst_size=sizes.astype(np.int32), burst_rep_img=burst_rep_img.astype(np.int32),
        image_ids=ids, image_burst=labels.astype(np.int32),
        mem_order=mem_order.astype(np.int32), mem_offset=mem_offset.astype(np.int64),
        vecs=R,
    )

    # ---- 6. representative (median) burst per node ----
    for v in range(N):
        pts = tree.bursts_under(v)
        med = np.median(R[pts], axis=0)
        tree.rep_burst[v] = pts[np.argmin(((R[pts] - med) ** 2).sum(axis=1))]

    print(f"Tree: {N} nodes, {len(tree.leaves())} leaves")
    return tree


VIEWER_HTML = r"""<!doctype html><meta charset="utf-8"><title>Cluster tree</title>
<style>
*{box-sizing:border-box}
body{margin:0;font:13px system-ui,sans-serif;display:flex;height:100vh;color:#222}
#side{width:360px;overflow:auto;border-right:1px solid #ccc;padding:6px;flex:none;background:#fafafa}
#main{flex:1;overflow:auto;padding:12px 16px}
.row{display:flex;align-items:center;gap:6px;padding:2px 4px;cursor:pointer;white-space:nowrap;border-radius:4px}
.row:hover{background:#e3eefc}.row.sel{background:#bcd7ff}
.row img{width:28px;height:28px;object-fit:cover;border-radius:3px;background:#ddd}
.tg{width:14px;text-align:center;color:#666;flex:none}
.ch{margin-left:16px}
h2{margin:4px 0}
.crumbs a{color:#06c;cursor:pointer}
.hdr{display:flex;gap:14px;align-items:center;margin:8px 0}
.hdr img{width:120px;height:120px;object-fit:cover;border-radius:6px;background:#ddd}
.cards{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 14px}
.card{width:120px;cursor:pointer;text-align:center;border:1px solid #ddd;border-radius:6px;padding:4px;background:#fff}
.card:hover{border-color:#06c}
.card img{width:110px;height:110px;object-fit:cover;border-radius:4px;background:#eee;display:block;margin:0 auto 3px}
.card small{color:#666;display:block}
.lvl{margin:8px 0 2px;font-weight:600}
.bar{margin:10px 0;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#grid{display:flex;flex-wrap:wrap;gap:6px}
figure{margin:0;text-align:center;font-size:11px;cursor:pointer}
figure img{display:block;object-fit:cover;background:#eee;border-radius:4px}
#modal{position:fixed;inset:0;background:rgba(0,0,0,.75);display:none;overflow:auto;padding:24px;z-index:9}
#mbox{background:#fff;border-radius:8px;padding:14px;max-width:1100px;margin:0 auto}
#frames{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
#frames img{height:160px;border-radius:4px}
button,select,input{font:inherit}
</style>
<div id="side"></div>
<div id="main">
 <div class="bar"><input id="q" size="30" placeholder="find image id, press Enter">
  <span id="qmsg" style="color:#a00"></span></div>
 <div class="crumbs" id="crumbs"></div>
 <div class="hdr"><img id="himg"><div id="hinfo"></div></div>
 <h3>Children</h3><div class="cards" id="kids"></div>
 <h3>Leaf scan <small>(BFS upward)</small>
  &nbsp;levels up: <select id="up" onchange="renderScan()">
  <option>0</option><option>1</option><option selected>2</option><option>3</option><option>4</option></select></h3>
 <div id="scan"></div>
 <h3>Bursts</h3>
 <div class="bar">
  <select id="src" onchange="resetGrid()">
   <option value="sub">everything under this node</option>
   <option value="own">only bursts that ended at this node</option></select>
  <select id="flt" onchange="resetGrid()">
   <option value="all">all</option><option value="noise">HDBSCAN noise only</option>
   <option value="clu">clustered only</option></select>
  <button onclick="reshuffle()">Reshuffle</button>
  <button onclick="more()">Show more</button>
  size <input id="sz" type="range" min="80" max="320" value="150" oninput="resize()">
  <span id="gcount"></span>
 </div>
 <div id="grid"></div>
</div>
<div id="modal" onclick="if(event.target===this)this.style.display='none'">
 <div id="mbox"><div id="mhead"></div><div id="frames"></div></div></div>
<script>
const D = __DATA__;
const IMG = id => D.base + id + ".jpg";
const fmt = n => n.toLocaleString();
const N = D.parent.length, K = D.kids;
const nb = v => D.hi[v] - D.lo[v];
K.forEach(k => k.sort((a, b) => nb(b) - nb(a)));
const E = {};
let cur = 0, pool = [], shown = 0;
const PAGE = 60;
const $ = id => document.getElementById(id);

/* ---------- sidebar (lazy) ---------- */
function mk(v) {
  const wrap = document.createElement("div"), row = document.createElement("div");
  row.className = "row";
  const t = document.createElement("span"); t.className = "tg";
  t.textContent = K[v].length ? "\u25B8" : "\u2022";
  t.onclick = e => { e.stopPropagation(); K[v].length && (E[v].open ? collapse(v) : expand(v)); };
  const im = document.createElement("img"); im.loading = "lazy"; im.src = IMG(D.rep[v]);
  const tx = document.createElement("span");
  tx.textContent = "n" + v + "  " + fmt(nb(v)) + " bursts \u00B7 " + fmt(D.ni[v]) + " imgs" +
                   (K[v].length ? "" : "  [leaf]");
  row.append(t, im, tx); row.onclick = () => select(v);
  const ch = document.createElement("div"); ch.className = "ch"; ch.style.display = "none";
  wrap.append(row, ch);
  E[v] = {wrap, row, ch, t, open: false, built: false};
  return wrap;
}
function expand(v) {
  const e = E[v];
  if (!e.built) { K[v].forEach(k => e.ch.appendChild(mk(k))); e.built = true; }
  e.open = true; e.ch.style.display = ""; e.t.textContent = "\u25BE";
}
function collapse(v) { const e = E[v]; e.open = false; e.ch.style.display = "none"; e.t.textContent = "\u25B8"; }
function ancestors(v) { const a = []; while (v !== 0) { v = D.parent[v]; a.push(v); } return a; }
function reveal(v) {
  ancestors(v).reverse().forEach(expand);
  document.querySelectorAll(".row.sel").forEach(r => r.classList.remove("sel"));
  E[v].row.classList.add("sel"); E[v].row.scrollIntoView({block: "nearest"});
}
$("side").appendChild(mk(0)); expand(0);

/* ---------- cards ---------- */
function card(v) {
  const d = document.createElement("div"); d.className = "card";
  d.innerHTML = '<img loading="lazy" src="' + IMG(D.rep[v]) + '"><div>n' + v + '</div><small>' +
    fmt(nb(v)) + ' bursts</small><small>' + fmt(D.ni[v]) + ' imgs</small>';
  d.onclick = () => select(v); return d;
}
function leavesUnder(v) {
  const out = []; for (let x = v; x <= D.tout[v]; x++) if (!K[x].length) out.push(x); return out;
}

/* ---------- selection ---------- */
function select(v) {
  cur = v; reveal(v);
  const cr = $("crumbs"); cr.innerHTML = "";
  ancestors(v).reverse().concat([v]).forEach((a, i) => {
    if (i) cr.append(" \u203A ");
    const s = document.createElement("a"); s.textContent = "n" + a; s.onclick = () => select(a); cr.append(s);
  });
  $("himg").src = IMG(D.rep[v]);
  $("hinfo").innerHTML = "<h2>Node n" + v + (K[v].length ? "" : " (leaf)") + "</h2>" +
    fmt(nb(v)) + " bursts \u00B7 " + fmt(D.ni[v]) + " images<br>" +
    "children: " + K[v].length + " \u00B7 leaves beneath: " + fmt(leavesUnder(v).length) +
    "<br>representative image: " + D.rep[v];
  const kd = $("kids"); kd.innerHTML = "";
  K[v].forEach(k => kd.appendChild(card(k)));
  if (!K[v].length) kd.textContent = "none (leaf)";
  renderScan(); resetGrid();
}
function renderScan() {
  const up = +$("up").value, box = $("scan"); box.innerHTML = "";
  const seen = new Set(); let c = cur;
  for (let lvl = 0; lvl <= up; lvl++) {
    const nw = leavesUnder(c).filter(l => !seen.has(l)); nw.forEach(l => seen.add(l));
    const h = document.createElement("div"); h.className = "lvl";
    h.textContent = "Level " + lvl + ": n" + c + "  (" + nw.length + " new leaves)";
    box.appendChild(h);
    const row = document.createElement("div"); row.className = "cards";
    nw.slice(0, 40).forEach(l => row.appendChild(card(l)));
    if (nw.length > 40) row.append("+" + (nw.length - 40) + " more");
    box.appendChild(row);
    if (c === 0) break; c = D.parent[c];
  }
}

/* ---------- burst grid ---------- */
function poolFor(v) {
  const own = $("src").value === "own";
  let p = D.border.slice(own ? D.olo[v] : D.lo[v], own ? D.ohi[v] : D.hi[v]);
  const f = $("flt").value;
  if (f === "noise") p = p.filter(b => D.bflat[b] === -1);
  if (f === "clu") p = p.filter(b => D.bflat[b] !== -1);
  return p;
}
function shuf(a) {
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
function resetGrid() { pool = shuf(poolFor(cur)); reshow(); }
function reshuffle() { shuf(pool); reshow(); }
function reshow() {
  shown = 0; $("grid").innerHTML = "";
  $("gcount").textContent = fmt(pool.length) + " bursts in this view";
  more();
}
function more() {
  const g = $("grid"), s = $("sz").value;
  pool.slice(shown, shown + PAGE).forEach(b => {
    const f = document.createElement("figure");
    f.innerHTML = '<img loading="lazy" src="' + IMG(D.brep[b]) + '" width="' + s + '" height="' + s +
      '">x' + D.bsize[b] + (D.bflat[b] === -1 ? " (noise)" : "");
    f.onclick = () => openBurst(b); g.appendChild(f);
  });
  shown += PAGE;
}
function resize() {
  const s = $("sz").value;
  document.querySelectorAll("#grid img").forEach(i => { i.width = s; i.height = s; });
}

/* ---------- burst modal ---------- */
function openBurst(b) {
  const fr = D.flat.slice(D.boff[b], D.boff[b + 1]), lim = 300;
  $("mhead").innerHTML = "<b>Burst " + b + "</b> \u00B7 " + fr.length + " frames \u00B7 ends at node " +
    '<a style="color:#06c;cursor:pointer" onclick="$(\'modal\').style.display=\'none\';select(' +
    D.bnode[b] + ')">n' + D.bnode[b] + "</a>" + (fr.length > lim ? " \u00B7 showing first " + lim : "");
  $("frames").innerHTML = "";
  fr.slice(0, lim).forEach(id => {
    const a = document.createElement("a"); a.href = IMG(id); a.target = "_blank"; a.title = id;
    const im = document.createElement("img"); im.loading = "lazy"; im.src = IMG(id); a.appendChild(im);
    $("frames").appendChild(a);
  });
  $("modal").style.display = "block";
}

/* ---------- search by image id ---------- */
$("q").onkeydown = e => {
  if (e.key !== "Enter") return;
  const id = $("q").value.trim().replace(/\.jpg$/i, ""), p = D.flat.indexOf(id);
  if (p < 0) { $("qmsg").textContent = "not found"; return; }
  $("qmsg").textContent = "";
  let lo = 0, hi = D.boff.length - 2;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (D.boff[m] <= p) lo = m; else hi = m - 1; }
  select(D.bnode[lo]); openBurst(lo);
};
select(0);
</script>"""

# ============================================================
# RUN
# ============================================================
JPEG_DIR = r"C:\Users\JAYANTA\Desktop\PythonCases\jpegs_v2"
HTML_PATH = "cluster_viewer.html"

if __name__ == "__main__":
    if TREE_PATH.exists() and not REBUILD:
        tree = ClusterTree.load(TREE_PATH)
        print("Loaded tree:", TREE_PATH)
    else:
        tree = build_tree()
        tree.save(TREE_PATH)
        print("Saved:", TREE_PATH.resolve())

    tree.export_html(JPEG_DIR, HTML_PATH)