# Goated Halo release package: the flake's lock-mode `release` package of a
# fork tag, reporting
#   gufo version <tag> (based on upstream <upstream>, <rev>)
# for example tag goated-0.1.20261211, upstream 0.41.0+88, rev bca023d5.
#
# cmakeFlags is word-split, so the spaced revision label goes through
# cmakeFlagsArray, whose later -D wins. The package's own install check then
# compares the full label.
{ source, tag, upstream, rev }:
assert builtins.match "goated-(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)\\.[0-9]{8}(-[1-9][0-9]*)?" tag != null;
assert builtins.match "[0-9]+\\.[0-9]+\\.[0-9]+\\+[0-9]+" upstream != null;
assert builtins.match "[0-9a-f]{8}" rev != null;
let
  flake = builtins.getFlake "git+file://${source}";
  release = flake.packages.${builtins.currentSystem}.release.override {
    releaseVersion = tag;
    revision = rev;
  };
  label = "based on upstream ${upstream}, ${rev}";
in
release.overrideAttrs (old:
  let
    installCheckPhase = builtins.replaceStrings [ "(${rev})" ] [ "(${label})" ] old.installCheckPhase;
  in
  # Fail rather than ship an unchecked version line if upstream rewords it.
  assert installCheckPhase != old.installCheckPhase;
  {
    preConfigure = (old.preConfigure or "") + ''
      cmakeFlagsArray+=('-DGUFO_REVISION=${label}')
    '';
    inherit installCheckPhase;
  })
