"""Install bounded DiT uploads into a verified, private replay tree."""
import shutil

from run_native import BASE, HERE, SOURCES, digest


def _replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected InfiniLM source around {before!r}")
    return source.replace(before, after, 1)


def install(tree, workers):
    if workers not in (1, 4, 8, 16):
        raise ValueError("Unsupported number of DiT copy workers")
    package = tree / "attention-identity-default-v1/python/infinilm"
    utils = package / "modeling_utils.py"
    residency = package / "multimodal/_h3_residency.py"
    helper = residency.with_name("_h3_staged_upload.py")
    if (not all(p.resolve().is_relative_to(tree) for p in (utils, residency, helper))
            or helper.is_symlink() or digest(utils) != BASE[utils.name]
            or digest(residency) != SOURCES[residency.name]):
        raise ValueError("Unexpected sources for DiT staging")

    source = utils.read_text(encoding="utf-8")
    start = source.index("def load_model_state_dict_by_file(")
    end = source.index("def load_model_state_dict_by_tensor(", start)
    body = source[start:end]
    param = "    raw_cache: Optional[Dict[str, tuple]] = None,\n"
    body = _replace_once(body, param, param + "    *, shard_reader=None,\n")
    body = _replace_once(body, "def read_shard(file_path):", "def read_shard(file_path, cache=raw_cache):")
    body = _replace_once(body, "raw_cache=raw_cache,", "raw_cache=cache,")
    anchor = "        for file_path, model_param in tqdm("
    body = _replace_once(body, anchor,
                         "        if shard_reader is not None:\n"
                         "            shards = shard_reader(file_list, read_shard)\n" + anchor)
    new_utils = source[:start] + body + source[end:]

    source = residency.read_text(encoding="utf-8")
    pin = "            if self.raw_cache and host_cache_pinned():\n"
    call = "            if self.load_weights:\n                load_model_state_dict_by_file("
    new_residency = _replace_once(source, pin,
        "            from ._h3_staged_upload import try_upload\n"
        "            staged = False\n"
        "            if self.raw_cache and host_cache_pinned():\n"
        f"                staged = try_upload(self, load_model_state_dict_by_file, _host_memory_available, {workers})\n"
        "            if not staged and self.raw_cache and host_cache_pinned():\n")
    new_residency = _replace_once(new_residency, call, call.replace("if self.load_weights:", "if self.load_weights and not staged:"))
    compile(new_utils, str(utils), "exec")
    compile(new_residency, str(residency), "exec")
    shutil.copyfile(HERE / helper.name, helper)
    utils.write_bytes(new_utils.encode())
    residency.write_bytes(new_residency.encode())
    return {p.name: digest(p) for p in (utils, residency, helper)}
