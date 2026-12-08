#!/usr/bin/env python3
"""Generate the D3D12 interface methods larp-gpu calls, with the windows
crate's exact signatures and stub bodies.

The facade reimplements the host's D3D12 surface over Vulkan. This script
keeps the *signatures* honest (copied from the vendored windows crate
metadata) while the bodies are filled in by hand, interface by interface.
It reads the compiler's missing-method list so only what is used is
generated.

Usage: gen_winapi_methods.py <cargo-check.log> <d3d12_methods.rs>

The windows crate source is found in the cargo registry; the facade's own
sources are read from `../src` next to this script (or the path in
$LARP_WINAPI_SRC) to learn which types exist, which names are aliases and
which methods are already implemented by hand.
"""
import glob
import os
import re
import sys

WINDOWS = glob.glob(os.path.expanduser('~/.cargo/registry/src/*/windows-0.62.2'))[0]
SRC = WINDOWS + '/src/Windows/Win32'

HERE = os.path.dirname(os.path.abspath(__file__))
FACADE = os.environ.get('LARP_WINAPI_SRC') or os.path.join(HERE, '..', 'src')
if not os.path.exists(os.path.join(FACADE, 'd3d12.rs')):
    FACADE = '/home/joey/gta6/larpcity-src/crates/larp-winapi/src'

LOG = sys.argv[1]
OUT = sys.argv[2]

# ---------------------------------------------------------------- windows side
methods = {}  # (interface, method) -> signature text
hierarchy = {}  # interface -> directly inherited interfaces


def normalize(signature):
    """Strip the method's own indentation so output is idempotent."""
    lines = signature.split('\n')
    first = lines[0]
    indent = len(first) - len(first.lstrip())
    pad = ' ' * indent
    return '\n'.join(line[len(pad):] if line.startswith(pad) else line.lstrip() for line in lines)


def parse_impls(text, into):
    lines = text.split('\n')
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        m = re.match(r'impl(?:\s*<[^>]*>)?\s+([A-Za-z0-9_]+)\s*\{', line)
        if not m:
            i += 1
            continue
        interface = m.group(1)
        depth = line.count('{') - line.count('}')
        i += 1
        while i < n and depth > 0:
            line = lines[i]
            fm = re.match(r'\s*pub (?:unsafe )?fn ([A-Za-z0-9_]+)', line)
            if fm:
                name = fm.group(1)
                signature = []
                paren = 0
                angle = 0
                bracket = 0
                j = i
                while j < n:
                    piece = lines[j]
                    signature.append(piece)
                    paren += piece.count('(') - piece.count(')')
                    bracket += piece.count('[') - piece.count(']')
                    arrows = piece.replace('->', '')
                    angle += arrows.count('<') - arrows.count('>')
                    brace = piece.count('{') - piece.count('}')
                    if brace > 0 and paren == 0 and angle == 0 and bracket == 0:
                        break
                    j += 1
                joined = '\n'.join(signature)
                joined = joined[: joined.index('{')].rstrip()
                into.setdefault((interface, name), normalize(joined))
                # The body's opening brace was skipped with the signature;
                # count it so its closing brace does not end the impl.
                depth += 1
                i = j + 1
                continue
            depth += line.count('{') - line.count('}')
            i += 1


HIERARCHY = re.compile(r'interface_hierarchy!\(\s*([^;]*?)\);', re.S)


def parse_hierarchy(text):
    for m in HIERARCHY.finditer(text):
        parts = [p.strip().split('::')[-1] for p in m.group(1).split(',')]
        parts = [p for p in parts if re.match(r'^I[A-Za-z0-9_]+$', p)]
        if parts:
            hierarchy.setdefault(parts[0], set()).update(parts[1:])


# Every Win32 module can declare interfaces (D3D12 has DXGI's, Direct3D has
# ID3DBlob, ...), so read them all instead of a hand-kept file list.
for path in glob.glob(SRC + '/**/*.rs', recursive=True):
    try:
        text = open(path, errors='replace').read()
    except OSError:
        continue
    parse_impls(text, methods)
    parse_hierarchy(text)


def bases(interface, seen=None):
    """Every interface `interface` inherits from, transitively."""
    seen = set() if seen is None else seen
    for base in hierarchy.get(interface, ()):
        if base not in seen:
            seen.add(base)
            bases(base, seen)
    return seen


def family_of(interface):
    """The versionless name: ID3D12Device8 -> ID3D12Device."""
    return re.sub(r'\d+$', '', interface)


def version_of(interface, family):
    suffix = interface[len(family):]
    return int(suffix) if suffix.isdigit() else 0


# ---------------------------------------------------------------- facade side
facade_text = ''
for name in ('d3d12.rs', 'dxgi.rs'):
    path = os.path.join(FACADE, name)
    if os.path.exists(path):
        facade_text += open(path).read() + '\n'


def facade_types(text):
    defined = set()
    aliases = {}
    # pub struct Foo / pub type Foo = Bar;
    for m in re.finditer(r'^pub struct ([A-Za-z0-9_]+)', text, re.M):
        defined.add(m.group(1))
    for m in re.finditer(r'^pub type ([A-Za-z0-9_]+)\s*=\s*([A-Za-z0-9_]+)\s*;', text, re.M):
        aliases[m.group(1)] = m.group(2)
        defined.add(m.group(1))
    # Interfaces made by the macros.
    for m in re.finditer(r'\b(?:marker_interface|object_interface)!\(([^;]*?)\);', text, re.S):
        for name in re.findall(r'\b(I[A-Za-z0-9_]+)\b', m.group(1)):
            defined.add(name)
    return defined, aliases


DEFINED, ALIASES = facade_types(facade_text)


def canonical(interface):
    """The facade type a method called on `interface` should live on."""
    seen = set()
    while interface in ALIASES and interface not in seen:
        seen.add(interface)
        interface = ALIASES[interface]
    return interface


def facade_impls(text):
    """Method names already implemented by hand, per facade type."""
    done = {}
    for m in re.finditer(r'^impl ([A-Za-z0-9_]+) \{', text, re.M):
        interface = m.group(1)
        depth = 1
        pos = m.end()
        body_start = pos
        names = done.setdefault(interface, set())
        for fm in re.finditer(r'^\s*pub (?:unsafe )?fn ([A-Za-z0-9_]+)', text[body_start:], re.M):
            # crude block check: count braces between body start and the fn
            segment = text[body_start:body_start + fm.start()]
            if segment.count('{') - segment.count('}') <= -1:
                break
            names.add(fm.group(1))
    return done


HAND_DONE = facade_impls(facade_text)

# ---------------------------------------------------------------- the log
log = open(LOG).read()
wanted = set()
for match in re.finditer(
    r'no method named `([A-Za-z0-9_]+)` found for .*?`(?:&)?'
    r'(?:windows::[A-Za-z0-9_:]+::)?([A-Za-z0-9_]+)`',
    log,
):
    method, interface = match.group(1), match.group(2)
    if interface.startswith(('ID3D12', 'IDXGI', 'ID3D')):
        wanted.add((method, interface))


# ---------------------------------------------------------------- lookup
def lookup(interface, method):
    """The windows signature for `interface::method`, following inheritance.

    Returns (signature, interface it came from) or (None, None).
    """
    if (interface, method) in methods:
        return methods[(interface, method)], interface
    # Versioned interfaces of the same family, newest first.
    family = family_of(interface)
    candidates = []
    for (iface, name), signature in methods.items():
        if name == method and family_of(iface) == family:
            candidates.append((version_of(iface, family), signature, iface))
    if candidates:
        candidates.sort()
        return candidates[-1][1], candidates[-1][2]
    # Methods declared on a base interface (ID3D12Object's SetName called on
    # ID3D12Resource, ...).
    for base in sorted(bases(interface), key=len):
        if (base, method) in methods:
            return methods[base, method], base
    # Last resort: any interface with that method, when it is unambiguous.
    found = {(signature, iface) for (iface, name), signature in methods.items() if name == method}
    if len({signature for signature, _ in found}) == 1:
        signature, iface = found.pop()
        return signature, iface
    return None, None


# Methods the metadata genuinely does not have, written by hand with the
# signature of their call sites (a `windows-core::Interface` helper here).
MANUAL = {
    ('ID3D12Device', 'query'): (
        'pub unsafe fn query(&self, iid: *const crate::core::GUID, interface: *mut *mut core::ffi::c_void) -> crate::Win32::Foundation::HRESULT'
    ),
}


def rewrite(signature):
    signature = signature.replace('windows_core::Result<', 'crate::core::Result<')
    signature = signature.replace('windows_core::', 'crate::core::')
    signature = signature.replace('windows::core::', 'crate::core::')
    signature = signature.replace('super::Dxgi::Common::', '__COMMON__::')
    signature = signature.replace('Common::', '__COMMON__::')
    signature = signature.replace('super::Dxgi::', 'crate::Win32::Graphics::Dxgi::')
    signature = signature.replace('super::Direct3D::', 'crate::Win32::Graphics::Direct3D::')
    signature = signature.replace('super::Foundation::', 'crate::Win32::Foundation::')
    signature = signature.replace('__COMMON__::', 'crate::Win32::Graphics::Dxgi::Common::')
    # Interface-valued parameters keep windows-core's Param bound; the
    # facade's Param accepts the interface, a reference or an option.
    signature = re.sub(r'(?:super::)+crate::', 'crate::', signature)
    # Generic interface parameters are made from raw object pointers in the
    # facade.
    signature = re.sub(r'(T\d*): crate::core::Interface', r'\1: crate::core::FromObject', signature)
    return signature


by_interface = {}
# The log only lists what was missing when it was written: methods generated
# for an earlier log (and still called) are kept from the file being
# regenerated.
existing = {}
if os.path.exists(OUT):
    parse_impls(open(OUT).read(), existing)
for (interface, method), signature in sorted(existing.items()):
    target = canonical(interface)
    if target not in DEFINED or method in HAND_DONE.get(target, ()):
        continue
    by_interface.setdefault(target, []).append((method, signature))

missing = []
from_base = []
deduped = 0
for method, interface in sorted(wanted):
    target = canonical(interface)
    if target not in DEFINED:
        # Keep the versioned name only if the facade knows it; otherwise fold
        # to the family base.
        folded = canonical(family_of(interface))
        if folded in DEFINED:
            target = folded
        else:
            missing.append((interface, method, 'no facade type'))
            continue
    if method in HAND_DONE.get(target, ()):
        deduped += 1
        continue
    signature, source = lookup(interface, method)
    if signature is None:
        signature = MANUAL.get((target, method))
        source = 'manual'
    if signature is None:
        missing.append((interface, method, 'not in metadata'))
        continue
    if source != target:
        from_base.append((target, method, source))
    entries = by_interface.setdefault(target, [])
    for index, (name, _) in enumerate(entries):
        if name == method:
            # The fresh metadata signature wins over an older generated one.
            entries[index] = (method, rewrite(signature))
            deduped += 1
            break
    else:
        entries.append((method, rewrite(signature)))

header = '''//! The D3D12 interface methods larp-gpu calls, generated with the
//! `windows` crate's exact signatures.
//!
//! Bodies are filled in interface by interface as the Vulkan backend grows;
//! a stub says which method is still to do. Generated by
//! `tools/gen_winapi_methods.py`; regenerate rather than edit signatures.

#![allow(non_snake_case, non_camel_case_types, unused_variables, unused_mut, dead_code, clippy::all)]

use crate::Win32::Graphics::Direct3D12::*;
use crate::Win32::Graphics::Direct3D::*;
use crate::Win32::Graphics::Dxgi::*;
use crate::Win32::Graphics::Dxgi::Common::*;
use crate::Win32::Foundation::*;
use crate::core::{Interface, FromObject, Result as CoreResult};
'''

out = [header]
for interface in sorted(by_interface):
    out.append(f'impl {interface} {{')
    for method, signature in sorted(by_interface[interface]):
        out.append('    ' + signature.replace('\n', '\n    ') + ' {')
        out.append(f'        unimplemented!("{interface}::{method}")')
        out.append('    }')
    out.append('}')
    out.append('')

open(OUT, 'w').write('\n'.join(out))
total = sum(len(v) for v in by_interface.values())
print(f'{total} methods over {len(by_interface)} interfaces -> {OUT}')
print(f'resolved through a base/versioned interface: {len(from_base)}')
for item in from_base:
    print('  ', item)
print(f'already implemented by hand or duplicated: {deduped}')
print(f'missing: {missing}')
