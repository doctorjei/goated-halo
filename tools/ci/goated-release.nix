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
    labelled = builtins.replaceStrings [ "(${rev})" ] [ "(${label})" ] old.installCheckPhase;
    # The kernel scratch check (upstream #2543) is a report on finished GPU
    # code. It moves out of the package build so that a failure keeps the
    # build: the workflow runs the same command on the result and, if it
    # fails, leaves the release a draft. Its command is the line naming
    # check-kernel-resources.py and the lines it continues onto.
    lines = builtins.filter builtins.isString (builtins.split "\n" labelled);
    split = builtins.foldl' (acc: line:
      if acc.more || builtins.match ".*check-kernel-resources[.]py.*" line != null then
        acc // { check = acc.check ++ [ line ]; more = builtins.match ".*\\\\[[:space:]]*" line != null; }
      else
        acc // { kept = acc.kept ++ [ line ]; })
      { kept = [ ]; check = [ ]; more = false; } lines;
    # builtins.split drops string context, so the store paths the phase names
    # (the device code check) would not be built; an empty substring of the
    # original carries its context back.
    context = builtins.substring 0 0 labelled;
    installCheckPhase = context + builtins.concatStringsSep "\n" split.kept;
  in
  # Fail rather than ship an unchecked version line if upstream rewords it.
  assert labelled != old.installCheckPhase;
  {
    preConfigure = (old.preConfigure or "") + ''
      cmakeFlagsArray+=('-DGUFO_REVISION=${label}')
    '';
    inherit installCheckPhase;
    # Empty for tags from before the check.
    passthru = (old.passthru or { }) // {
      kernelResourceCheck = context + builtins.concatStringsSep "\n" split.check;
    };
  })
