"""Language Pack discovery, loading, validation, and template scaffolding."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import threading
from typing import Any, Callable

import yaml
from PIL import Image, ImageFont
from pydantic import ValidationError

from im_translator.core.paths import safe_resolve_under, validate_pack_id
from im_translator.core.schemas import (
    GlossaryEntry,
    GlyphsMetaConfig,
    LanguageClass,
    PackManifest,
    PostprocessResult,
    RendererType,
    ValidationIssue,
    ValidationReport,
    WritingDirection,
)
from im_translator.core.settings import detect_project_root

PostprocessFn = Callable[[str, dict[str, Any] | None], dict[str, Any]]


@dataclass
class LoadedPack:
    """Fully loaded Language Pack with resolved paths and optional assets."""

    path: Path
    manifest: PackManifest
    glyphs_meta: GlyphsMetaConfig | None = None
    glossary: list[GlossaryEntry] = field(default_factory=list)
    grammar_text: str = ""
    postprocess_fn: PostprocessFn | None = None
    postprocess_module_path: Path | None = None
    _postprocess_lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def pack_id(self) -> str:
        return self.manifest.id

    @property
    def has_postprocess_module(self) -> bool:
        return self.postprocess_fn is not None or (
            self.postprocess_module_path is not None and self.postprocess_module_path.is_file()
        )

    def resolve_path(self, rel_or_abs: str | None) -> Path | None:
        if not rel_or_abs:
            return None
        return safe_resolve_under(self.path, rel_or_abs)

    def apply_postprocess(self, raw_text: str, context: dict[str, Any] | None = None) -> PostprocessResult:
        if self.postprocess_fn is None and self.postprocess_module_path is not None and self.postprocess_module_path.is_file():
            with self._postprocess_lock:
                if self.postprocess_fn is None:
                    self.postprocess_fn = _load_postprocess_fn(self.postprocess_module_path)
        if self.postprocess_fn is None:
            return PostprocessResult(text=raw_text, original_script=raw_text)
        result = self.postprocess_fn(raw_text, context or {})
        if isinstance(result, PostprocessResult):
            return result
        if isinstance(result, dict):
            return PostprocessResult.model_validate(result)
        raise TypeError("postprocess.transform() must return a dict or PostprocessResult")


def discover_packs(packs_dir: Path) -> list[Path]:
    """List pack directories containing a manifest.yaml file."""
    if not packs_dir.exists():
        return []
    result: list[Path] = []
    for child in sorted(packs_dir.iterdir()):
        if child.is_dir() and (child / "manifest.yaml").is_file():
            result.append(child)
    return result


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a YAML mapping/object")
    return data


def _load_glossary_entries(glossary_path: Path) -> list[GlossaryEntry]:
    with glossary_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if isinstance(raw, dict) and "entries" in raw:
        raw = raw["entries"]
    if not isinstance(raw, list):
        raise ValueError("glossary.json must be a JSON array or an object with 'entries' list")
    return [GlossaryEntry.model_validate(item) for item in raw]


def _load_postprocess_fn(module_path: Path) -> PostprocessFn:
    mod_hash = hashlib.sha256(str(module_path.resolve()).encode("utf-8")).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(f"im_translator_pack_{module_path.stem}_{mod_hash}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module spec from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    fn = getattr(module, "transform", None)
    if fn is None or not callable(fn):
        sys.modules.pop(spec.name, None)
        raise AttributeError(f"{module_path} must define a callable 'transform(raw_text, context)' function")
    return fn


def _validate_postprocess_ast(mod_path: Path, mod_rel: str, issues: list[ValidationIssue]) -> None:
    """Statically validate postprocess.py syntax and `transform` signature without executing code."""
    try:
        source = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(mod_path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        issues.append(ValidationIssue(level="error", file=mod_rel, message=f"Invalid postprocess module: {exc}"))
        return

    transform_defs = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform"
    ]
    if not transform_defs:
        issues.append(
            ValidationIssue(
                level="error",
                file=mod_rel,
                message="Module must define a top-level 'def transform(raw_text, context=None)' function.",
            )
        )
        return

    fn_node = transform_defs[0]
    total_pos_args = len(fn_node.args.posonlyargs) + len(fn_node.args.args)
    required_pos_args = total_pos_args - len(fn_node.args.defaults)
    has_required_kwonly = any(d is None for d in fn_node.args.kw_defaults)
    if not ((total_pos_args >= 2 or fn_node.args.vararg is not None) and required_pos_args <= 2 and not has_required_kwonly):
        issues.append(
            ValidationIssue(
                level="error",
                file=mod_rel,
                message="transform() must accept (raw_text, context=None) without extra required parameters.",
            )
        )


def load_pack(pack_dir: Path, *, load_postprocess_code: bool = False) -> LoadedPack:
    """Load a Language Pack from disk without executing untrusted postprocess code unless requested."""
    pack_dir = pack_dir.resolve()
    manifest_path = pack_dir / "manifest.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.yaml in {pack_dir}")

    manifest = PackManifest.model_validate(_load_yaml_dict(manifest_path))

    glyphs_meta: GlyphsMetaConfig | None = None
    if manifest.script.renderer == RendererType.SPRITES and manifest.script.glyphs_meta:
        meta_path = safe_resolve_under(pack_dir, manifest.script.glyphs_meta)
        if meta_path.is_file():
            glyphs_meta = GlyphsMetaConfig.model_validate(_load_yaml_dict(meta_path))

    glossary: list[GlossaryEntry] = []
    if manifest.translation.glossary_path:
        glossary_path = safe_resolve_under(pack_dir, manifest.translation.glossary_path)
        if glossary_path.is_file():
            glossary = _load_glossary_entries(glossary_path)

    grammar_text = ""
    if manifest.translation.grammar_path:
        grammar_path = safe_resolve_under(pack_dir, manifest.translation.grammar_path)
        if grammar_path.is_file():
            grammar_text = grammar_path.read_text(encoding="utf-8")

    postprocess_fn: PostprocessFn | None = None
    postprocess_module_path: Path | None = None
    if manifest.postprocess.module_path:
        mod_path = safe_resolve_under(pack_dir, manifest.postprocess.module_path)
        if mod_path.is_file():
            postprocess_module_path = mod_path
            if load_postprocess_code and manifest.postprocess.enabled:
                postprocess_fn = _load_postprocess_fn(mod_path)

    return LoadedPack(
        path=pack_dir,
        manifest=manifest,
        glyphs_meta=glyphs_meta,
        glossary=glossary,
        grammar_text=grammar_text,
        postprocess_fn=postprocess_fn,
        postprocess_module_path=postprocess_module_path,
    )


def _validate_sprites(pack_dir: Path, manifest: PackManifest, issues: list[ValidationIssue]) -> None:
    glyphs_rel = manifest.script.glyphs_dir or "glyphs"
    meta_rel = manifest.script.glyphs_meta or "glyphs_meta.yaml"
    try:
        glyphs_dir = safe_resolve_under(pack_dir, glyphs_rel)
    except ValueError as exc:
        issues.append(ValidationIssue(level="error", file=str(glyphs_rel), message=str(exc)))
        return
    try:
        meta_path = safe_resolve_under(pack_dir, meta_rel)
    except ValueError as exc:
        issues.append(ValidationIssue(level="error", file=meta_rel, message=str(exc)))
        return

    if not glyphs_dir.is_dir():
        issues.append(ValidationIssue(level="error", file=str(manifest.script.glyphs_dir), message="Glyphs directory does not exist."))
        return
    if not meta_path.is_file():
        issues.append(ValidationIssue(level="error", file=meta_rel, message="Missing glyphs_meta.yaml required for sprites renderer."))
        return

    try:
        meta = GlyphsMetaConfig.model_validate(_load_yaml_dict(meta_path))
    except (ValidationError, ValueError, yaml.YAMLError) as exc:
        issues.append(ValidationIssue(level="error", file=meta_rel, message=f"Invalid glyphs_meta.yaml: {exc}"))
        return

    if not meta.glyphs:
        issues.append(ValidationIssue(level="warning", file=meta_rel, message="No glyph entries defined in glyphs_meta.yaml."))

    for symbol, entry in meta.glyphs.items():
        for rel_file in entry.files:
            try:
                sprite_path = safe_resolve_under(glyphs_dir, rel_file)
            except ValueError as exc:
                issues.append(ValidationIssue(level="error", file=rel_file, message=f"Unsafe sprite path for glyph '{symbol}': {exc}"))
                continue
            if not sprite_path.is_file():
                issues.append(ValidationIssue(level="error", file=f"{manifest.script.glyphs_dir}/{rel_file}", message=f"Missing sprite file for glyph '{symbol}'."))
                continue
            try:
                with Image.open(sprite_path) as img:
                    if img.width < 2 or img.height < 2:
                        issues.append(ValidationIssue(level="error", file=rel_file, message=f"Sprite '{rel_file}' dimensions too small ({img.width}x{img.height})."))
                    elif "A" not in img.getbands():
                        issues.append(ValidationIssue(level="warning", file=rel_file, message=f"Sprite '{rel_file}' has no alpha channel; transparent RGBA PNG is recommended."))
            except Exception as exc:
                issues.append(ValidationIssue(level="error", file=rel_file, message=f"Failed to read sprite image '{rel_file}': {exc}"))

    missing_charset = [ch for ch in manifest.script.charset if ch not in meta.glyphs and not ch.isspace()]
    if missing_charset:
        preview = "".join(missing_charset[:12])
        suffix = "..." if len(missing_charset) > 12 else ""
        issues.append(
            ValidationIssue(
                level="warning",
                file=meta_rel,
                message=f"Charset characters missing from glyphs_meta.yaml ({len(missing_charset)}): '{preview}{suffix}'.",
            )
        )


def _validate_font(pack_dir: Path, manifest: PackManifest, issues: list[ValidationIssue]) -> None:
    font_rel = manifest.script.font_path or "font.ttf"
    try:
        font_path = safe_resolve_under(pack_dir, font_rel)
    except ValueError as exc:
        issues.append(ValidationIssue(level="error", file=font_rel, message=str(exc)))
        return
    if not font_path.is_file():
        issues.append(ValidationIssue(level="error", file=font_rel, message=f"Font file '{font_rel}' does not exist."))
        return
    try:
        ImageFont.truetype(str(font_path), size=32)
    except Exception as exc:
        issues.append(ValidationIssue(level="error", file=font_rel, message=f"Pillow failed to load font '{font_rel}': {exc}"))


def validate_pack(pack_dir: Path) -> ValidationReport:
    """Validate a Language Pack directory and return structured issues."""
    pack_dir = pack_dir.resolve()
    pack_id = pack_dir.name
    issues: list[ValidationIssue] = []

    manifest_path = pack_dir / "manifest.yaml"
    if not manifest_path.is_file():
        issues.append(ValidationIssue(level="error", file="manifest.yaml", message="Missing manifest.yaml."))
        return ValidationReport(pack_id=pack_id, pack_dir=str(pack_dir), valid=False, issues=issues)

    try:
        manifest = PackManifest.model_validate(_load_yaml_dict(manifest_path))
        pack_id = manifest.id
    except (ValidationError, ValueError, yaml.YAMLError) as exc:
        issues.append(ValidationIssue(level="error", file="manifest.yaml", message=f"Invalid manifest.yaml: {exc}"))
        return ValidationReport(pack_id=pack_id, pack_dir=str(pack_dir), valid=False, issues=issues)

    if manifest.id != pack_dir.name:
        issues.append(
            ValidationIssue(
                level="warning",
                file="manifest.yaml",
                message=f"manifest.id ('{manifest.id}') differs from folder name ('{pack_dir.name}').",
            )
        )

    if manifest.script.renderer == RendererType.SPRITES:
        _validate_sprites(pack_dir, manifest, issues)
    else:
        _validate_font(pack_dir, manifest, issues)

    if manifest.postprocess.enabled:
        mod_rel = manifest.postprocess.module_path or "postprocess.py"
        try:
            mod_path = safe_resolve_under(pack_dir, mod_rel)
            if not mod_path.is_file():
                issues.append(ValidationIssue(level="error", file=mod_rel, message="postprocess.enabled is true, but postprocess module file is missing."))
            else:
                _validate_postprocess_ast(mod_path, mod_rel, issues)
        except ValueError as exc:
            issues.append(ValidationIssue(level="error", file=mod_rel, message=str(exc)))
    else:
        issues.append(ValidationIssue(level="info", file="manifest.yaml", message="Intermediate postprocess layer is disabled (direct OCR -> Translator)."))

    if manifest.translation.glossary_path:
        try:
            g_path = safe_resolve_under(pack_dir, manifest.translation.glossary_path)
            if not g_path.is_file():
                issues.append(ValidationIssue(level="warning", file=manifest.translation.glossary_path, message="Glossary file configured in manifest was not found."))
            else:
                try:
                    _load_glossary_entries(g_path)
                except Exception as exc:
                    issues.append(ValidationIssue(level="error", file=manifest.translation.glossary_path, message=f"Invalid glossary JSON: {exc}"))
        except ValueError as exc:
            issues.append(ValidationIssue(level="error", file=manifest.translation.glossary_path, message=str(exc)))

    if manifest.translation.grammar_path:
        try:
            gr_path = safe_resolve_under(pack_dir, manifest.translation.grammar_path)
            if not gr_path.is_file():
                issues.append(ValidationIssue(level="warning", file=manifest.translation.grammar_path, message="Grammar markdown file configured in manifest was not found."))
        except ValueError as exc:
            issues.append(ValidationIssue(level="error", file=manifest.translation.grammar_path, message=str(exc)))

    has_errors = any(item.level == "error" for item in issues)
    return ValidationReport(pack_id=pack_id, pack_dir=str(pack_dir), valid=not has_errors, issues=issues)


def create_pack_from_templates(
    packs_dir: Path,
    pack_id: str,
    name: str,
    language_class: LanguageClass = LanguageClass.CONLANG,
    renderer: RendererType = RendererType.SPRITES,
    direction: WritingDirection = WritingDirection.LTR,
    enable_postprocess: bool = False,
    templates_dir: Path | None = None,
) -> Path:
    """Scaffold a new Language Pack directory from docs/templates/."""
    validate_pack_id(pack_id)
    pack_dir = safe_resolve_under(packs_dir, pack_id)
    if pack_dir.exists():
        raise FileExistsError(f"Pack directory already exists: {pack_dir}")

    t_dir = templates_dir or (detect_project_root() / "docs" / "templates")
    pack_dir.mkdir(parents=True, exist_ok=False)

    manifest = PackManifest(
        id=pack_id,
        name=name,
        description=f"{name} language pack ({language_class.value}).",
        language_class=language_class,
        source_lang_code=pack_id,
        intermediate_lang_code="eu" if language_class == LanguageClass.CIPHER else None,
    )
    manifest.script.direction = direction
    manifest.script.renderer = renderer
    manifest.postprocess.enabled = enable_postprocess

    with (pack_dir / "manifest.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(manifest.model_dump(mode="json"), fh, sort_keys=False, allow_unicode=True)

    if renderer == RendererType.SPRITES:
        (pack_dir / "glyphs").mkdir(parents=True, exist_ok=True)
        meta_tpl = t_dir / "glyphs_meta.template.yaml"
        if meta_tpl.is_file():
            shutil.copyfile(meta_tpl, pack_dir / "glyphs_meta.yaml")
        else:
            meta = GlyphsMetaConfig()
            with (pack_dir / "glyphs_meta.yaml").open("w", encoding="utf-8") as fh:
                yaml.safe_dump(meta.model_dump(mode="json"), fh, sort_keys=False, allow_unicode=True)

    glossary_tpl = t_dir / "glossary.template.json"
    if glossary_tpl.is_file():
        shutil.copyfile(glossary_tpl, pack_dir / "glossary.json")
    else:
        (pack_dir / "glossary.json").write_text("[]\n", encoding="utf-8")

    grammar_tpl = t_dir / "grammar.template.md"
    if grammar_tpl.is_file():
        grammar_content = grammar_tpl.read_text(encoding="utf-8")
        grammar_content = grammar_content.replace("<LANGUAGE_NAME>", name).replace("<pack_id>", pack_id)
        (pack_dir / "grammar.md").write_text(grammar_content, encoding="utf-8")
    else:
        (pack_dir / "grammar.md").write_text(f"# Grammar Guide for {name} ({pack_id})\n", encoding="utf-8")

    if enable_postprocess:
        post_tpl = t_dir / "postprocess.template.py"
        if post_tpl.is_file():
            shutil.copyfile(post_tpl, pack_dir / "postprocess.py")

    return pack_dir
