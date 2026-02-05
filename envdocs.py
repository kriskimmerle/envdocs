#!/usr/bin/env python3
"""
envdocs - Environment Variable Documentation Generator

Zero-dependency tool that scans Python code for environment variable usage
and generates .env.example files and markdown documentation.

Usage:
    envdocs [OPTIONS] [PATH]
    envdocs .
    envdocs --output .env.example src/
    envdocs --markdown docs/ENV.md .

Author: Molty (github.com/kriskimmerle)
License: MIT
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


__version__ = "0.1.0"


class VarSource(Enum):
    """Source pattern where the env var was found."""
    OS_ENVIRON = "os.environ"
    OS_GETENV = "os.getenv"
    OS_ENVIRON_GET = "os.environ.get"
    PYDANTIC_FIELD = "pydantic Field"
    DECOUPLE = "python-decouple"
    ENVIRONS = "environs"
    DOTENV = "dotenv"
    UNKNOWN = "unknown"


@dataclass
class EnvVar:
    """Represents a discovered environment variable."""
    name: str
    default: str | None = None
    source: VarSource = VarSource.UNKNOWN
    required: bool = True
    sensitive: bool = False
    type_hint: str | None = None
    description: str | None = None
    file: str | None = None
    line: int | None = None
    usages: int = 1

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, EnvVar):
            return self.name == other.name
        return False


@dataclass
class ScanResult:
    """Result of scanning a codebase."""
    env_vars: dict[str, EnvVar] = field(default_factory=dict)
    files_scanned: int = 0
    dynamic_usages: list[tuple[str, int, str]] = field(default_factory=list)

    def add_var(self, var: EnvVar) -> None:
        """Add or merge an environment variable."""
        if var.name in self.env_vars:
            existing = self.env_vars[var.name]
            existing.usages += 1
            # Merge info: prefer non-None values
            if var.default is not None and existing.default is None:
                existing.default = var.default
            if var.type_hint is not None and existing.type_hint is None:
                existing.type_hint = var.type_hint
            if var.description is not None and existing.description is None:
                existing.description = var.description
            # If any usage is required, mark as required
            if var.required:
                existing.required = True
        else:
            self.env_vars[var.name] = var


# =============================================================================
# Sensitive Variable Detection
# =============================================================================

SENSITIVE_PATTERNS = [
    r'SECRET',
    r'PASSWORD',
    r'PASSWD',
    r'TOKEN',
    r'API[_-]?KEY',
    r'PRIVATE[_-]?KEY',
    r'AUTH',
    r'CREDENTIAL',
    r'ACCESS[_-]?KEY',
    r'SIGNING[_-]?KEY',
    r'ENCRYPTION[_-]?KEY',
    r'DATABASE[_-]?URL',  # Often contains password
    r'DSN',  # Database connection string
    r'CONN[_-]?STRING',
]


def is_sensitive_var(name: str) -> bool:
    """Check if variable name suggests sensitive data."""
    name_upper = name.upper()
    return any(re.search(p, name_upper) for p in SENSITIVE_PATTERNS)


# =============================================================================
# AST-Based Scanner
# =============================================================================

class EnvVarVisitor(ast.NodeVisitor):
    """AST visitor that extracts environment variable usage."""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.env_vars: list[EnvVar] = []
        self.dynamic_usages: list[tuple[str, int, str]] = []
        self.imports: dict[str, str] = {}  # alias -> module
        
    def visit_Import(self, node: ast.Import) -> None:
        """Track imports."""
        for alias in node.names:
            name = alias.asname if alias.asname else alias.name
            self.imports[name] = alias.name
        self.generic_visit(node)
    
    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Track from imports."""
        if node.module:
            for alias in node.names:
                name = alias.asname if alias.asname else alias.name
                self.imports[name] = f"{node.module}.{alias.name}"
        self.generic_visit(node)
    
    def visit_Subscript(self, node: ast.Subscript) -> None:
        """Handle os.environ['VAR'] and os.environ["VAR"]."""
        if self._is_os_environ(node.value):
            var_name = self._extract_string_key(node.slice)
            if var_name:
                self.env_vars.append(EnvVar(
                    name=var_name,
                    source=VarSource.OS_ENVIRON,
                    required=True,  # Direct subscript raises KeyError
                    sensitive=is_sensitive_var(var_name),
                    file=self.filepath,
                    line=node.lineno,
                ))
            elif isinstance(node.slice, ast.Name):
                # Dynamic key: os.environ[some_var]
                self.dynamic_usages.append((
                    self.filepath,
                    node.lineno,
                    f"os.environ[{node.slice.id}]"
                ))
        self.generic_visit(node)
    
    def visit_Call(self, node: ast.Call) -> None:
        """Handle function calls: os.getenv(), os.environ.get(), etc."""
        func_name = self._get_func_name(node)
        
        # os.getenv('VAR') or os.getenv('VAR', default)
        if func_name in ('os.getenv', 'getenv'):
            self._handle_getenv(node, VarSource.OS_GETENV)
        
        # os.environ.get('VAR') or os.environ.get('VAR', default)
        elif func_name == 'os.environ.get' or self._is_environ_get(node):
            self._handle_getenv(node, VarSource.OS_ENVIRON_GET)
        
        # python-decouple: config('VAR')
        elif func_name in ('config', 'decouple.config'):
            self._handle_decouple(node)
        
        # environs: env.str('VAR'), env.int('VAR'), etc.
        elif self._is_environs_call(node):
            self._handle_environs(node)
        
        self.generic_visit(node)
    
    def _is_os_environ(self, node: ast.AST) -> bool:
        """Check if node is os.environ."""
        if isinstance(node, ast.Attribute):
            if node.attr == 'environ' and isinstance(node.value, ast.Name):
                return node.value.id == 'os'
        elif isinstance(node, ast.Name):
            return node.id == 'environ' and 'os.environ' in self.imports.get('environ', '')
        return False
    
    def _is_environ_get(self, node: ast.Call) -> bool:
        """Check if call is os.environ.get()."""
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'get':
            return self._is_os_environ(node.func.value)
        return False
    
    def _is_environs_call(self, node: ast.Call) -> bool:
        """Check if call is an environs method like env.str(), env.int()."""
        if isinstance(node.func, ast.Attribute):
            if node.func.attr in ('str', 'int', 'bool', 'float', 'list', 'dict', 'json', 'url'):
                if isinstance(node.func.value, ast.Name):
                    return node.func.value.id in ('env', 'environ')
        return False
    
    def _get_func_name(self, node: ast.Call) -> str:
        """Get the full function name from a Call node."""
        if isinstance(node.func, ast.Name):
            return node.func.id
        elif isinstance(node.func, ast.Attribute):
            parts = []
            current = node.func
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            return '.'.join(reversed(parts))
        return ""
    
    def _extract_string_key(self, node: ast.AST) -> str | None:
        """Extract a string literal from an AST node."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        elif isinstance(node, ast.Str):  # Python 3.7 compat
            return node.s
        return None
    
    def _extract_default(self, node: ast.AST) -> tuple[str | None, bool]:
        """Extract default value and whether it's required."""
        if isinstance(node, ast.Constant):
            if node.value is None:
                return None, False
            return repr(node.value), False
        elif isinstance(node, ast.Str):
            return repr(node.s), False
        elif isinstance(node, ast.Num):
            return repr(node.n), False
        elif isinstance(node, ast.NameConstant):
            return repr(node.value), False
        elif isinstance(node, ast.Name):
            return f"<{node.id}>", False
        elif isinstance(node, ast.Call):
            # Could be a function call for default
            return "<computed>", False
        return None, True
    
    def _handle_getenv(self, node: ast.Call, source: VarSource) -> None:
        """Handle os.getenv() or os.environ.get() calls."""
        if not node.args:
            return
        
        var_name = self._extract_string_key(node.args[0])
        if not var_name:
            # Dynamic variable name
            if isinstance(node.args[0], ast.Name):
                self.dynamic_usages.append((
                    self.filepath,
                    node.lineno,
                    f"{source.value}({node.args[0].id})"
                ))
            return
        
        default = None
        required = True
        
        # Check for default in args or kwargs
        if len(node.args) > 1:
            default, required = self._extract_default(node.args[1])
        else:
            for kw in node.keywords:
                if kw.arg == 'default':
                    default, required = self._extract_default(kw.value)
                    break
        
        self.env_vars.append(EnvVar(
            name=var_name,
            default=default,
            source=source,
            required=required,
            sensitive=is_sensitive_var(var_name),
            file=self.filepath,
            line=node.lineno,
        ))
    
    def _handle_decouple(self, node: ast.Call) -> None:
        """Handle python-decouple config() calls."""
        if not node.args:
            return
        
        var_name = self._extract_string_key(node.args[0])
        if not var_name:
            return
        
        default = None
        required = True
        type_hint = None
        
        for kw in node.keywords:
            if kw.arg == 'default':
                default, required = self._extract_default(kw.value)
            elif kw.arg == 'cast':
                if isinstance(kw.value, ast.Name):
                    type_hint = kw.value.id
        
        self.env_vars.append(EnvVar(
            name=var_name,
            default=default,
            source=VarSource.DECOUPLE,
            required=required,
            sensitive=is_sensitive_var(var_name),
            type_hint=type_hint,
            file=self.filepath,
            line=node.lineno,
        ))
    
    def _handle_environs(self, node: ast.Call) -> None:
        """Handle environs env.str(), env.int(), etc. calls."""
        if not node.args:
            return
        
        var_name = self._extract_string_key(node.args[0])
        if not var_name:
            return
        
        default = None
        required = True
        
        # Type hint from method name
        type_hint = None
        if isinstance(node.func, ast.Attribute):
            type_hint = node.func.attr
        
        if len(node.args) > 1:
            default, required = self._extract_default(node.args[1])
        else:
            for kw in node.keywords:
                if kw.arg == 'default':
                    default, required = self._extract_default(kw.value)
                    break
        
        self.env_vars.append(EnvVar(
            name=var_name,
            default=default,
            source=VarSource.ENVIRONS,
            required=required,
            sensitive=is_sensitive_var(var_name),
            type_hint=type_hint,
            file=self.filepath,
            line=node.lineno,
        ))


def scan_file(filepath: Path) -> tuple[list[EnvVar], list[tuple[str, int, str]]]:
    """Scan a Python file for environment variable usage."""
    try:
        content = filepath.read_text(encoding='utf-8')
    except Exception:
        return [], []
    
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return [], []
    
    visitor = EnvVarVisitor(str(filepath))
    visitor.visit(tree)
    
    return visitor.env_vars, visitor.dynamic_usages


def scan_directory(path: Path) -> ScanResult:
    """Scan a directory for environment variable usage."""
    result = ScanResult()
    
    if path.is_file():
        files = [path]
    else:
        files = list(path.rglob('*.py'))
    
    # Filter out common non-source directories
    skip_dirs = {'__pycache__', '.venv', 'venv', '.git', 'node_modules', 
                 '.tox', 'build', 'dist', '.eggs', '*.egg-info'}
    
    for filepath in files:
        if any(d in filepath.parts for d in skip_dirs):
            continue
        
        env_vars, dynamic = scan_file(filepath)
        result.files_scanned += 1
        
        for var in env_vars:
            result.add_var(var)
        
        result.dynamic_usages.extend(dynamic)
    
    return result


# =============================================================================
# Output Generators
# =============================================================================

def generate_env_example(result: ScanResult, mask_sensitive: bool = True) -> str:
    """Generate .env.example file content."""
    lines = [
        "# Environment Variables",
        "# Generated by envdocs",
        "# https://github.com/kriskimmerle/envdocs",
        "",
    ]
    
    # Group by required/optional
    required_vars = []
    optional_vars = []
    
    for var in sorted(result.env_vars.values(), key=lambda v: v.name):
        if var.required:
            required_vars.append(var)
        else:
            optional_vars.append(var)
    
    if required_vars:
        lines.append("# === Required Variables ===")
        lines.append("")
        for var in required_vars:
            lines.extend(_format_env_var(var, mask_sensitive))
        lines.append("")
    
    if optional_vars:
        lines.append("# === Optional Variables ===")
        lines.append("")
        for var in optional_vars:
            lines.extend(_format_env_var(var, mask_sensitive))
    
    return '\n'.join(lines)


def _format_env_var(var: EnvVar, mask_sensitive: bool) -> list[str]:
    """Format a single env var for .env.example."""
    lines = []
    
    # Add description/metadata as comment
    meta_parts = []
    if var.type_hint:
        meta_parts.append(f"Type: {var.type_hint}")
    if var.source != VarSource.UNKNOWN:
        meta_parts.append(f"Source: {var.source.value}")
    if var.sensitive:
        meta_parts.append("⚠️ Sensitive")
    
    if meta_parts:
        lines.append(f"# {' | '.join(meta_parts)}")
    
    # Determine value
    if var.sensitive and mask_sensitive:
        value = "<your-secret-here>"
    elif var.default is not None:
        # Clean up the default value
        value = var.default.strip("'\"")
    else:
        value = ""
    
    lines.append(f"{var.name}={value}")
    lines.append("")
    
    return lines


def generate_markdown(result: ScanResult) -> str:
    """Generate markdown documentation for environment variables."""
    lines = [
        "# Environment Variables",
        "",
        "This document describes the environment variables used by this application.",
        "",
        f"**Total Variables:** {len(result.env_vars)}",
        f"**Required:** {sum(1 for v in result.env_vars.values() if v.required)}",
        f"**Optional:** {sum(1 for v in result.env_vars.values() if not v.required)}",
        "",
    ]
    
    # Required variables table
    required = [v for v in result.env_vars.values() if v.required]
    if required:
        lines.append("## Required Variables")
        lines.append("")
        lines.append("| Variable | Type | Sensitive | Source |")
        lines.append("|----------|------|-----------|--------|")
        for var in sorted(required, key=lambda v: v.name):
            sensitive = "⚠️ Yes" if var.sensitive else "No"
            type_hint = var.type_hint or "string"
            lines.append(f"| `{var.name}` | {type_hint} | {sensitive} | {var.source.value} |")
        lines.append("")
    
    # Optional variables table
    optional = [v for v in result.env_vars.values() if not v.required]
    if optional:
        lines.append("## Optional Variables")
        lines.append("")
        lines.append("| Variable | Default | Type | Sensitive |")
        lines.append("|----------|---------|------|-----------|")
        for var in sorted(optional, key=lambda v: v.name):
            sensitive = "⚠️ Yes" if var.sensitive else "No"
            type_hint = var.type_hint or "string"
            default = var.default if var.default and not var.sensitive else "-"
            lines.append(f"| `{var.name}` | `{default}` | {type_hint} | {sensitive} |")
        lines.append("")
    
    # Dynamic usages warning
    if result.dynamic_usages:
        lines.append("## ⚠️ Dynamic Variable Access")
        lines.append("")
        lines.append("The following locations use dynamic variable names that couldn't be statically analyzed:")
        lines.append("")
        for filepath, lineno, usage in result.dynamic_usages:
            lines.append(f"- `{filepath}:{lineno}` — `{usage}`")
        lines.append("")
    
    # Detailed variable list
    lines.append("## Variable Details")
    lines.append("")
    
    for var in sorted(result.env_vars.values(), key=lambda v: v.name):
        lines.append(f"### `{var.name}`")
        lines.append("")
        
        if var.description:
            lines.append(var.description)
            lines.append("")
        
        lines.append(f"- **Required:** {'Yes' if var.required else 'No'}")
        lines.append(f"- **Sensitive:** {'Yes ⚠️' if var.sensitive else 'No'}")
        if var.type_hint:
            lines.append(f"- **Type:** {var.type_hint}")
        if var.default and not var.sensitive:
            lines.append(f"- **Default:** `{var.default}`")
        lines.append(f"- **Source Pattern:** {var.source.value}")
        if var.file and var.line:
            lines.append(f"- **First Usage:** `{var.file}:{var.line}`")
        if var.usages > 1:
            lines.append(f"- **Total Usages:** {var.usages}")
        lines.append("")
    
    return '\n'.join(lines)


def generate_json(result: ScanResult) -> str:
    """Generate JSON output."""
    data = {
        "variables": [
            {
                "name": var.name,
                "required": var.required,
                "sensitive": var.sensitive,
                "default": var.default,
                "type": var.type_hint,
                "source": var.source.value,
                "usages": var.usages,
                "first_usage": {
                    "file": var.file,
                    "line": var.line,
                } if var.file else None,
            }
            for var in sorted(result.env_vars.values(), key=lambda v: v.name)
        ],
        "summary": {
            "total": len(result.env_vars),
            "required": sum(1 for v in result.env_vars.values() if v.required),
            "optional": sum(1 for v in result.env_vars.values() if not v.required),
            "sensitive": sum(1 for v in result.env_vars.values() if v.sensitive),
            "files_scanned": result.files_scanned,
        },
        "dynamic_usages": [
            {"file": f, "line": l, "pattern": p}
            for f, l, p in result.dynamic_usages
        ],
    }
    return json.dumps(data, indent=2)


# =============================================================================
# Main CLI
# =============================================================================

def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Environment Variable Documentation Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Detects environment variable usage patterns:
  - os.environ['VAR']
  - os.environ.get('VAR', default)
  - os.getenv('VAR', default)
  - python-decouple: config('VAR')
  - environs: env.str('VAR')

Output formats:
  --output FILE.env     Generate .env.example file
  --markdown FILE.md    Generate markdown documentation
  --json                Output JSON to stdout

Examples:
  envdocs .
  envdocs --output .env.example src/
  envdocs --markdown docs/ENV.md .
  envdocs --json . > env-vars.json
        """
    )
    
    parser.add_argument('path', nargs='?', default='.', help='File or directory to scan')
    parser.add_argument('--output', '-o', type=str, help='Output .env.example file path')
    parser.add_argument('--markdown', '-m', type=str, help='Output markdown documentation path')
    parser.add_argument('--json', '-j', action='store_true', help='Output JSON to stdout')
    parser.add_argument('--no-mask', action='store_true', help="Don't mask sensitive defaults")
    parser.add_argument('--version', action='version', version=f'envdocs {__version__}')
    
    args = parser.parse_args()
    
    path = Path(args.path)
    if not path.exists():
        print(f"Error: Path not found: {path}", file=sys.stderr)
        return 1
    
    # Scan
    result = scan_directory(path)
    
    if not result.env_vars:
        print("No environment variables found.")
        return 0
    
    # Output
    if args.json:
        print(generate_json(result))
    elif args.markdown:
        md_content = generate_markdown(result)
        Path(args.markdown).write_text(md_content, encoding='utf-8')
        print(f"Wrote markdown to {args.markdown}")
    elif args.output:
        env_content = generate_env_example(result, mask_sensitive=not args.no_mask)
        Path(args.output).write_text(env_content, encoding='utf-8')
        print(f"Wrote .env.example to {args.output}")
    else:
        # Default: print summary and .env.example to stdout
        print(f"Found {len(result.env_vars)} environment variables in {result.files_scanned} files")
        print(f"  Required: {sum(1 for v in result.env_vars.values() if v.required)}")
        print(f"  Optional: {sum(1 for v in result.env_vars.values() if not v.required)}")
        print(f"  Sensitive: {sum(1 for v in result.env_vars.values() if v.sensitive)}")
        
        if result.dynamic_usages:
            print(f"  Dynamic usages: {len(result.dynamic_usages)} (manual review needed)")
        
        print()
        print("=" * 40)
        print(generate_env_example(result, mask_sensitive=not args.no_mask))
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
