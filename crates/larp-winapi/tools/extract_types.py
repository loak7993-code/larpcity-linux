#!/usr/bin/env python3
"""Append missing D3D12/DXGI/D3D type definitions to the larp-winapi facade.

The facade mirrors the `windows` crate's shapes, so it copies the exact
definitions (derives, repr, Default impls) out of the vendored windows crate
source instead of re-declaring them by hand. Existing definitions are never
rewritten; only names not yet present are appended, with their transitive
type closure.

Usage: extract_types.py NAME [NAME ...]
(stdout goes to the facade source files' directories: pass --apply to write)
"""
import glob
import re
import sys

WINDOWS = glob.glob('/home/joey/.cargo/registry/src/*/windows-0.62.2')[0]
SRC = WINDOWS + '/src/Windows/Win32'
FILES = [
    SRC + '/Graphics/Direct3D12/mod.rs',
    SRC + '/Graphics/Dxgi/mod.rs',
    SRC + '/Graphics/Dxgi/Common/mod.rs',
    SRC + '/Graphics/Direct3D/mod.rs',
    SRC + '/Foundation/mod.rs',
]
DEST = '/home/joey/gta6/larpcity-src/crates/larp-winapi/src'
TARGETS = {'d3d12': 'd3d12_types.rs', 'dxgi': 'dxgi_types.rs', 'd3d': 'd3d_types.rs'}


def defs_of(text, base):
    lines = text.split('\n')
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    n = len(lines)

    def attrs(index):
        out, k = [], index - 1
        while k >= 0:
            stripped = lines[k].strip()
            if stripped.startswith('#['):
                start = k
                while start > 0 and lines[start - 1].strip().startswith('#['):
                    start -= 1
                block = '\n'.join(lines[start:k + 1])
                if not block.lstrip().startswith('#[cfg('):
                    out.append(block)
                k = start - 1
                continue
            if stripped == '':
                k -= 1
                continue
            break
        return '\n'.join(reversed(out)) + ('\n' if out else '')

    defs = {}
    i = 0
    while i < n:
        line = lines[i]
        m = re.match(r'pub (struct|enum|union) ([A-Za-z0-9_]+)', line)
        m2 = re.match(r'pub const ([A-Za-z0-9_]+)\s*:', line)
        m3 = re.match(r'pub type ([A-Za-z0-9_]+)', line)
        if m:
            kind, name = m.group(1), m.group(2)
            if line.rstrip().endswith(';'):
                defs[name] = (kind, attrs(i) + line, base + offsets[i])
                i += 1
                continue
            depth, j, started = 0, i, False
            while j < n:
                depth += lines[j].count('{') - lines[j].count('}')
                started = started or '{' in lines[j]
                if started and depth == 0:
                    break
                j += 1
            end = offsets[j] + len(lines[j])
            defs[name] = (kind, attrs(i) + text[offsets[i]:end], base + offsets[i])
            i = j + 1
            continue
        if m2:
            defs[m2.group(1)] = ('const', attrs(i) + line, base + offsets[i])
            i += 1
            continue
        if m3:
            defs[m3.group(1)] = ('type', attrs(i) + line, base + offsets[i])
            i += 1
            continue
        i += 1
    return defs


def impls_of(text):
    lines = text.split('\n')
    offsets, pos = [], 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    n = len(lines)
    impls = {}
    i = 0
    while i < n:
        line = lines[i]
        m = re.match(r'impl(?:<[^>]*>)?\s+(?:([A-Za-z0-9_:]+)\s+for\s+)?([A-Za-z0-9_]+)', line)
        if m and ('{' in line or (i + 1 < n and lines[i + 1].strip().startswith('{'))):
            target = m.group(2)
            depth, j, started = 0, i, False
            while j < n:
                depth += lines[j].count('{') - lines[j].count('}')
                started = started or '{' in lines[j]
                if started and depth == 0:
                    break
                j += 1
            end = offsets[j] + len(lines[j])
            impls.setdefault(target, []).append(text[offsets[i]:end])
            i = j + 1
            continue
        i += 1
    return impls


def is_interface(name):
    return name.startswith(('ID3D12', 'IDXGI', 'ID3D'))


def main():
    names = [n for n in sys.argv[1:] if not n.startswith('--')]
    apply = '--apply' in sys.argv
    all_defs, all_impls, order = {}, {}, {}
    for file_index, path in enumerate(FILES):
        text = open(path).read()
        for name, value in defs_of(text, file_index * 10**9).items():
            all_defs.setdefault(name, value)
        for name, value in impls_of(text).items():
            all_impls.setdefault(name, []).extend(value)

    existing = set()
    for filename in TARGETS.values():
        existing.update(re.findall(
            r'^pub (?:struct|enum|union|const|type) ([A-Za-z0-9_]+)',
            open(f'{DEST}/{filename}').read(), re.M))

    identifier = re.compile(r'\b((?:D3D12|DXGI|D3D)_?[A-Za-z0-9_]*)\b')
    needed, queue = set(), list(names)
    while queue:
        name = queue.pop()
        if name in needed or name in existing or is_interface(name) or name not in all_defs:
            continue
        needed.add(name)
        chunk = all_defs[name][1] + '\n' + '\n'.join(all_impls.get(name, []))
        queue.extend(identifier.findall(chunk))

    def rewrite(chunk):
        chunk = chunk.replace('super::Dxgi::Common::', '__C__::')
        chunk = chunk.replace('Common::', '__C__::')
        chunk = chunk.replace('super::super::Foundation::', 'crate::Win32::Foundation::')
        chunk = chunk.replace('super::Dxgi::', 'crate::Win32::Graphics::Dxgi::')
        chunk = chunk.replace('super::Direct3D::', 'crate::Win32::Graphics::Direct3D::')
        chunk = chunk.replace('super::Foundation::', 'crate::Win32::Foundation::')
        chunk = chunk.replace('super::Gdi::', 'crate::Win32::Graphics::Gdi::')
        chunk = chunk.replace('__C__::', 'crate::Win32::Graphics::Dxgi::Common::')
        chunk = chunk.replace('windows_core::', 'crate::core::')
        chunk = re.sub(r'crate::core::HRESULT\(([^)]*)\)', r'(\1 as i32)', chunk)
        chunk = re.sub(r'(0x[0-9A-Fa-f]+_u32) as _ as i32', r'\1 as i32', chunk)
        return '\n'.join(l for l in chunk.split('\n') if not re.match(r'\s*#\[cfg\(', l))

    for key, filename in TARGETS.items():
        chunk = [rewrite(all_defs[n][1] + '\n' + '\n'.join(all_impls.get(n, [])))
                 for n in sorted(needed, key=lambda n: all_defs[n][2])
                 if (n.startswith('DXGI_') and key == 'dxgi')
                 or (n.startswith('D3D12_') and key == 'd3d12')
                 or (not n.startswith(('DXGI_', 'D3D12_')) and key == 'd3d')]
        if not chunk:
            continue
        text = '\n'.join(chunk)
        if apply:
            with open(f'{DEST}/{filename}', 'a') as handle:
                handle.write(text + '\n')
        else:
            print(f'// ---- {filename}')
            print(text)
    if apply:
        print(f'appended {len(needed)} definitions', file=sys.stderr)


if __name__ == '__main__':
    main()
