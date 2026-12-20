"""Build parallel launchers beside the checksummed G49-A scripts, never in place."""

from __future__ import annotations

import shutil
from pathlib import Path

from . import g49_bundle as bundle
from . import g49_parallel, multi_object_spec


def _unique(text: str, marker: str) -> int:
    count = text.count(marker)
    if count != 1:
        raise ValueError(f"Expected one frozen driver marker {marker!r}, found {count}")
    return text.index(marker)


def _once(text: str, marker: str, replacement: str) -> str:
    pos = _unique(text, marker)
    return text[:pos] + replacement + text[pos + len(marker) :]


def _between(text: str, start: str, end: str, body: str) -> str:
    a, b = _unique(text, start), _unique(text, end)
    if b <= a:
        raise ValueError(f"Expected {start!r} before {end!r} in frozen driver")
    return text[:a] + body + text[b:]


def _bridge_builder(driver: Path) -> str:
    """A rejected refinement leaves the verified history mesh unchanged."""
    source = (driver / "bridge/build.py").read_text()
    start = '                if not r["changed"]:'
    end = "            data(p,h)"
    return _between(
        source,
        start,
        end,
        """                if r["changed"] is True:
                    p,h=str(g35/r["file"]),r["hash"]
                elif (model == "history" and r["changed"] is False
                      and r["reason"] == "no consistent improvement on holdout"
                      and r["mesh"] == t["mesh"] and t["mesh"]):
                    p,h=t["path"],t["mesh"]
                    print("G35 retained history mesh", s, u, h, r["reason"], flush=True)
                else:
                    raise ValueError(
                        f"G35 proposal unavailable: {model} {i} {r['reason']}"
                    )
""",
    )


def _resident_files(driver: Path, devices: list[str], batch: int) -> dict[Path, str]:
    """Keep the original launch scripts and their guards available for verification."""
    if type(batch) is not int or not 1 <= batch <= 32:
        raise ValueError("MASt3R batch size must be in [1, 32]")
    folder = driver / "matcher"
    folder.mkdir(exist_ok=True)
    src = Path(__file__).parents[1]
    files = {
        folder / path.name: path.read_text()
        for path in (
            src / "runtime/g49_match.py",
            src / "runtime/g49_projection.py",
            src / "backends/mast3r_pool.py",
            src / "workers/mast3r_worker.py",
            src / "workers/mast3r_service_worker.py",
        )
    }
    launcher = f"/opt/cog4d/{bundle.DRIVER}/matcher/g49_match.py"
    geometry = (driver / "geometry/match.sh").read_text()
    call = '"$SAM4D_MAIN_PYTHON" -B "$V/resume_cpu/resume_existing.py"'
    # Concurrent geometry groups must have disjoint candidate devices.
    select = (
        f"export COG4D_MATCH_BATCH={batch} COG4D_MATCH_GPUS={','.join(devices)}\n"
        "if [[ ${COG4D_MATCH_LANES:-1} = 2 ]]; then\n"
        "  case $first in\n"
        f"    {devices[0]}) export COG4D_MATCH_GPUS={','.join(devices[::2])} ;;\n"
        f"    {devices[1]}) export COG4D_MATCH_GPUS={','.join(devices[1::2])} ;;\n"
        "    *) exit 2 ;;\n  esac\nfi\n"
    )
    loop = 'for scene in "$@"; do'
    geometry = _once(geometry, loop, select + loop)
    files[driver / "geometry/parallel_match.sh"] = _once(
        geometry,
        call,
        f'"$SAM4D_MAIN_PYTHON" -B {launcher} "$V/resume_cpu/resume_existing.py"',
    )

    # Retry jobs use the same pinned backend but issue only three pairs at a
    # time. Keep one model through successive observations of each retry job.
    base = (driver / "base/run.sh").read_text()
    retry = '"$SAM4D_MAIN_PYTHON" -B retry.py'
    files[driver / "base/parallel_retry.sh"] = _once(
        base,
        retry,
        f'COG4D_MATCH_BATCH={batch} "$SAM4D_MAIN_PYTHON" -B {launcher} retry.py',
    )

    downstream = (driver / "lineage/downstream.py").read_text()
    dispatch = "    subprocess.run([*command, dest.name, *map(str, argv)]"
    # Execute the emitted script in the same directory with the original $0
    # and positional parameters. The verified go.sh on disk stays untouched.
    wrapper = f'''    if dest.name == "go.sh":
        text = dest.read_text()
        call = '"$SAM4D_MAIN_PYTHON" -B match.py'
        if text.count(call) != 1:
            raise ValueError("Unexpected MASt3R slot launcher")
        env.pop("COG4D_MATCH_GPUS", None)
        env["COG4D_MATCH_BATCH"] = "{batch}"
        launch = call.replace("-B ", "-B {launcher} ")
        command = ["bash", "-c", text.replace(call, launch)]
'''
    files[driver / "lineage/parallel_downstream.py"] = _once(
        downstream, dispatch, wrapper + dispatch
    )
    return files


def _mask_script(text: str) -> str:
    """Each scene has a separate input and output. Join all writers before pre."""
    start = "    for s in pan spin multi_obj; do\n"
    end = ' "base/mask_$s"\n    done\n'
    text = _once(text, start, "    pids=()\n" + start + "      (\n")
    return _once(text, end, ''' "base/mask_$s"
      ) &
      pids+=("$!")
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
    exit "$rc"
''')


def _overlap_geometry(text: str) -> str:
    """Use idle devices during warm-up. Keep the original low-memory schedule."""
    calc = text[_unique(text, "calc7(){"):_unique(text, "paired calc7 calc8\n")]
    text = _once(text, calc, "")
    text = _once(text, "paired warm7 warm8\n", calc + """warm(){ paired warm7 warm8; }
independent(){ paired calc7 calc8; }
early=0
if (( $(awk '/^MemAvailable:/{print $2}' /proc/meminfo) >= 167772160 )); then
  early=1
  paired warm independent
else
  warm
fi
""")
    # The depth jobs read both geometry locks. Retry needs pre and a free GPU.
    text = _once(text, 'priors & prior=$!\npaired calc7 calc8\nwait "$prior"\n', "")
    retry = text[_unique(text, "  sleep 2\n"):_unique(text, "\n}\nd8(){")]
    text = _once(text, retry + "\n", "")
    return _once(text, "paired d7 d8\n", """depth(){ paired d7 d8; }
shape_job(){ stamp shape bash base/run.sh "$t" shape; }
mask_job(){ stamp mask bash base/parallel_mask.sh "$t" mask; }
parallel_priors(){
  paired shape_job mask_job
  stamp pre bash base/run.sh "$t" pre
}
if (( early )); then
  paired parallel_priors depth
else
  paired priors independent
  depth
fi
""" + retry + "\n")


def _after_script(text: str, command: str, devices: list[str], resident: bool) -> str:
    first, second = devices[:2]
    retry = devices[2] if len(devices) > 2 else first
    match_script = "parallel_match.sh" if resident else "match.sh"
    retry_script = "parallel_retry.sh" if resident else "run.sh"
    lanes = "COG4D_MATCH_LANES=2 " if resident else ""

    # Run proposals before the large geometry arrays occupy the host's RAM.
    match = _unique(text, "match7(){")
    proposals = _unique(text, "pro7(){")
    verify = _unique(text, "stamp g06-verify")
    wait = _unique(text, 'wait "$cpupid"')
    if not match < proposals < verify < wait:
        raise ValueError("Unexpected frozen driver order for proposal verification")
    text = (
        text[:match]
        + f'stamp completion-shards {command} --trial "$t" --stage proposals\n'
        + text[verify:wait]
        + text[match:proposals]
        + text[wait:]
    )
    text = _once(
        text,
        'wait "$cpupid"\n',
        'wait "$cpupid"\n' + f'{command} --trial "$t" --stage release-pairs\n',
    )
    text = _between(
        text,
        "anc7(){",
        "stamp anchor-verify",
        f'stamp anchor-shards {command} --trial "$t" --stage anchors\n',
    )

    # Bind only the device argument of each frozen command. Keep the delimiter
    # in each marker so a changed argument such as 10 cannot match slot 1.
    for prefix, slot in (
        ('stamp recovery bash raw/bottle.sh "$T" ', 0),
        ('stamp extra-bottle bash base/run.sh "$t" bottle ', 0),
        ('stamp extra-book bash base/run.sh "$t" book ', 1),
    ):
        text = _once(text, f"{prefix}{slot};", f"{prefix}{devices[slot]};")
    for prefix, slot in (
        ('stamp pi3 gpu "$g6/geometry" ', 0),
        ('stamp native gpu "$g10/match" ', 0),
        ('stamp mono gpu "$g6/geometry" ', 1),
        ('stamp pi3x gpu "$g6/geometry" ', 1),
        ('stamp depth6-moge gpu "$g6/depth" ', 1),
        ('stamp depth6-pi3x gpu "$g6/depth" ', 1),
        ('stamp depth18-moge gpu "$g18/depth" ', 0),
        ('stamp depth18-pi3x gpu "$g18/depth" ', 1),
    ):
        device = devices[slot + 2] if len(devices) >= 8 else devices[slot]
        text = _once(text, f"{prefix}{slot} ", f"{prefix}{device} ")
    for slot, group in enumerate(("matches7", "matches8")):
        text = _once(
            text,
            f'stamp {group} bash geometry/match.sh "$t" {slot} ',
            f'stamp {group} bash geometry/{match_script} "$t" {devices[slot]} ',
        )
    text = _once(
        text,
        '  stamp retry bash base/run.sh "$t" retry 0\n',
        f'  sleep 2\n  stamp retry bash base/{retry_script} "$t" retry {retry}\n',
    )
    for stage, folder in (("bridge", "bridge"), ("solve", "lineage")):
        text = _once(
            text,
            f'stamp {stage} bash {folder}/run.sh "$t" 0 1\n',
            f'stamp {stage} bash {folder}/parallel.sh "$t" {first} {second}\n',
        )
    # Avoid a concurrent peak on hosts staging 1080p tracks in tmpfs.
    text = _once(
        text,
        "\npaired match7 match8\n",
        f"""
if (( $(awk '/^MemAvailable:/{{print $2}}' /proc/meminfo) >= 167772160 )); then
  {lanes}paired match7 match8
else
  match7
  match8
fi
""",
    )
    return _overlap_geometry(text) if len(devices) >= 8 else text


def resume_command(code: Path, trial: str, completed: tuple[str, ...]) -> list[str]:
    """Reuse a restored trial and skip only caller-verified front scenes."""
    if not set(completed).issubset(g49_parallel.SCENES):
        raise ValueError("Unknown completed front scene")
    script = (code / "parallel_predict.sh").read_text()
    directory = f"{bundle.DRIVER}/$trial"
    script = _once(
        script,
        f'[[ ! -e {directory} ]] || {{ echo "Trial directory already exists"; exit 2; }}',
        f'[[ -d {directory} ]] || {{ echo "Missing restored trial directory"; exit 2; }}',
    )
    script = _once(script, 'mkdir "$trial"\n', "")
    if set(completed) == set(g49_parallel.SCENES):
        script = _between(
            script,
            "/opt/sam3d/bin/python -B g49_parallel.py --gpus ",
            "bash parallel_after.sh",
            "",
        )
    elif completed:
        script = _once(
            script, " --jobs ", f" --completed {' '.join(completed)} --jobs "
        )
    return ["bash", "-c", script, "parallel_predict.sh", trial]


def install(code: Path, gpus: str, batch_size: int | None = None) -> dict[str, str]:
    """Schedule the same sealed workers, with one writer per scene or object."""
    pairs = g49_parallel._pairs(gpus)
    devices = gpus.split(",")
    driver = code / bundle.DRIVER
    queue = driver / "g49_parallel.py"
    command = f"/opt/sam3d/bin/python -B g49_parallel.py --gpus {gpus}"
    predict = (code / "predict.sh").read_text()
    predict = _once(predict, "for gpu in 0 1;", f"for gpu in {' '.join(devices)};")
    predict = _between(
        predict,
        "for scene in " + " ".join(multi_object_spec.SCENES) + "; do",
        "bash run_after.sh",
        f'{command} --trial "$trial" --jobs {len(pairs)}\n',
    )
    predict = _once(predict, "bash run_after.sh", "bash parallel_after.sh")

    after = _after_script(
        (driver / "run_after.sh").read_text(), command, devices, batch_size is not None
    )
    bridge = _between(
        (driver / "bridge/run.sh").read_text(),
        "lane() {",
        '"$P" -Bu bridge/build.py',
        f'{command} --trial "$trial" --stage raw-match\n',
    )
    solve = _between(
        (driver / "lineage/run.sh").read_text(),
        "lane() {",
        "step check-code",
        "pair() {\n    " + command + ' --trial "$trial" --stage "$1"\n}\n',
    )
    files = {
        driver / "multi_object_spec.py": Path(multi_object_spec.__file__).read_text(),
        code / "parallel_predict.sh": predict,
        driver / "bridge/parallel.sh": _once(
            bridge, '"$P" -Bu bridge/build.py', '"$P" -Bu bridge/parallel_build.py'
        ),
        driver / "bridge/parallel_build.py": _bridge_builder(driver),
        driver / "lineage/parallel.sh": solve,
        driver / "parallel_after.sh": after,
    }
    if len(devices) >= 8:
        files[driver / "base/parallel_mask.sh"] = _mask_script(
            (driver / "base/run.sh").read_text()
        )
    if batch_size is not None:
        files.update(_resident_files(driver, devices, batch_size))
    shutil.copyfile(Path(g49_parallel.__file__), queue)
    for path, content in files.items():
        temp = path.with_suffix(".tmp")
        temp.write_text(content)
        temp.replace(path)
    return {str(f.relative_to(code)): bundle.digest(f) for f in [queue, *files]}
