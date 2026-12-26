// Private session directory of one run of the Linux miner.
//
// Tor, lyrebird and the hand-SASS cubin must be files on disk to be executed or loaded: they are
// unpacked from the executable into a fresh directory created with mkdtemp (mode 0700, owned by
// this user) under the first of $TMPDIR, /tmp, $XDG_RUNTIME_DIR, ~/.cache that is writable and not
// mounted noexec. The directory is removed when the program ends; one left behind by a run that
// was killed is removed at the next start (a live run holds an flock on <dir>/lock, so other
// instances leave its directory alone).
#pragma once
#include <string>

namespace plinux {

class Session {
   public:
    // Creates the directory at first use. Throws std::runtime_error if none can be created.
    static std::string dir();
    // Unpacks an embedded file into the session directory (once) and checks its SHA-256 against
    // the value recorded at build time. Returns its path. Throws if the file is not embedded or
    // cannot be written.
    static std::string extract(const std::string& name);
    // Removes the directory (call after Tor has stopped). Safe to call more than once.
    static void remove();
    // Removes session directories of this user whose owner process is gone.
    static void remove_leftovers();
};

// Recursive delete that never follows symbolic links.
void remove_tree(const std::string& path);

}  // namespace plinux
