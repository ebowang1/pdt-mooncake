"""Rebuild two real Mooncake objects in a private directory. No site-package writes."""
from pathlib import Path
import hashlib, json, os, shlex, shutil, subprocess, sys

work = Path(__file__).resolve().parent
root = Path(os.environ["BASEP"])
build = root / "build"

def run(argv, cwd=work):
    subprocess.run(argv, cwd=cwd, check=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def edit(src, old, new):
    if src.count(old) != 1:
        raise RuntimeError("unsupported Mooncake source: "+old)
    return src.replace(old, new)

def endpoint(src):
    src = edit(src, "    const size_t requested = usable_count;", """
    auto &pd = pds::gate;
    auto is_pd = [&](const Transport::Slice *s) {
        return s->opcode == Transport::TransferRequest::WRITE &&
            s->memory_type == Transport::Slice::MEMORY_HBM &&
            pd.match((uint64_t)s->source_addr, s->rdma.dest_addr, s->length, s->target_id);
    };
    // Keep an ordered prefix. Never send later WRITEs ahead of a blocked WRITE.
    const size_t requested = usable_count;""")
    src = edit(src, "        // Never prepare more charged READs", """
        bool charge_pd = is_pd(slice_list[start]);
        int prefix = 1;
        while (prefix < wr_count && is_pd(slice_list[start+prefix]) == charge_pd)
            ++prefix;
        wr_count = prefix;
        if (charge_pd) {
            if (pd.paused()) break;
            wr_count = std::min(wr_count, int(pd.available()));
            if (!wr_count) break;
        }
        // Never prepare more charged READs""")
    src = edit(src, "        bool deferred = false;", """        bool deferred = false;
        uint64_t pd_start = 0;""")
    src = edit(src, "                rc = ibv_post_send(qp_list_[qp_index], wr_list.data(), &bad_wr);",
               """                if (charge_pd && !pd.reserve(wr_count)) {
                    deferred = true;
                } else {
                    if (charge_pd) pd_start = pds::now();
                    rc = ibv_post_send(qp_list_[qp_index], wr_list.data(), &bad_wr);
                }""")
    src = edit(src, "        if (deferred || rc) {", """        if (charge_pd && !deferred) {
            pd.posted(pd_start, accepted);
            if (rc) { ++pd.errors; pd.release(wr_count-accepted); }
        }
        if (deferred || rc) {""")
    return src

def worker(src):
    needle = "int nr_poll = context_.poll(kPollCount, wc, cq_index);"
    src = edit(src, needle, needle + "\n        const auto pd_cq = nr_poll > 0 ? pds::now() : 0;")
    needle = "            // Covers success, retry, flushed QPs"
    return edit(src, needle, """            if (slice->opcode == Transport::TransferRequest::WRITE &&
                slice->memory_type == Transport::Slice::MEMORY_HBM &&
                pds::gate.match((uint64_t)slice->source_addr, slice->rdma.dest_addr,
                                slice->length, slice->target_id)) {
                if (wc[i].status != IBV_WC_SUCCESS || wc[i].opcode != IBV_WC_RDMA_WRITE ||
                    slice->length != 65536) ++pds::gate.errors;
                pds::gate.completed(pd_cq);
            }
"""+needle)

def main():
    run(["g++","-O3","-pthread","-std=c++17","-fPIC","-shared","wire.cpp","-o","libpds.so","-libverbs"])
    if sys.argv[1] == "d":
        return
    assert sha(root/"mooncake/engine.so").startswith("eb9c0ad3ed6a717a")
    if not (work/"mooncake").exists():
        shutil.copytree(root/"mooncake",work/"mooncake",ignore=shutil.ignore_patterns("engine.so","__pycache__"))
    objects = []
    for item in json.loads((build/"compile_commands.json").read_text()):
        p = Path(item["file"])
        if p.name not in ("rdma_endpoint.cpp","worker_pool.cpp"):
            continue
        transform, version = (endpoint,"49453ce5f122f322") if p.name=="rdma_endpoint.cpp" else (worker,"b21b5a005160c39a")
        assert sha(p).startswith(version), p
        dest = work/p.name
        dest.write_text('#include "pd_gate.hpp"\n'+transform(p.read_text()))
        cmd = shlex.split(item["command"])
        objects.append(str(dest)+".o")
        cmd[cmd.index("-o")+1] = objects[-1]
        cmd[cmd.index(str(p))] = str(dest)
        run(cmd+["-I"+str(p.parent),"-g0"],item["directory"])
    assert len(objects)==2
    integ = build/"mooncake-integration"
    cmd = [x.replace("\\$ORIGIN","$ORIGIN") for x in shlex.split((integ/"CMakeFiles/engine.dir/link.txt").read_text())]
    cmd[cmd.index("-o")+1] = str(work/"mooncake/engine.so")
    k = next(i for i,x in enumerate(cmd) if x.endswith("libtransfer_engine.a"))
    cmd[k:k] = objects + [str(work/"libpds.so")]
    run(cmd,integ)
    print("isolated engine",sha(work/"mooncake/engine.so"))

if __name__=="__main__":
    main()
