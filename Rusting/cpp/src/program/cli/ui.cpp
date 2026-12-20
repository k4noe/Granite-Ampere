#include "ui.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/platform/system.hpp"

#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::program::cli {

/// `basalt --ui [args...]` (also `--UI`, `ui`): starts the Granite-Basalt TUI with no model loaded.
/// The TUI chooses a local `.basalt` model or an online provider from `/models`; when it launches a local model it
/// starts this same engine binary through `GRANITE_BASALT_ENGINE`.  The working directory is left as the caller's so
/// the agent's tools operate in the user's workspace, not in the install root.
int ui_subcommand(int argc, char** argv) {
    std::vector<std::string> extra;
    for (int i = 2; i < argc; ++i) extra.emplace_back(argv[i]);
    const std::string exe = basalt::platform::module_path();
    if (exe.empty()) {
        basalt::log::error("basalt --ui", "cannot find this binary");
        return 1;
    }
    const std::string root = basalt::platform::install_root();
    if (root.empty()) {
        basalt::log::error("basalt --ui", "cannot find the directory above this binary");
        return 1;
    }
    const size_t cut = exe.find_last_of("/\\");
    const std::string exe_dir = cut == std::string::npos ? std::string() : exe.substr(0, cut);
    // Phase A2: the Rust TUI binary is preferred when present beside the engine / in bin, then the Python fallback.
    std::string rust_tui;
    uint64_t size = 0;
    for (const std::string& candidate : {
             exe_dir + "/granite-basalt-tui.exe",
             exe_dir + "/tui/granite-basalt-tui.exe",
             root + "/bin/granite-basalt-tui.exe",
             root + "/granite-basalt-tui.exe",
             root + "/target/release/granite-basalt-tui.exe",
             root + "/Rusting/target/release/granite-basalt-tui.exe",
             root + "/Rusting/target/debug/granite-basalt-tui.exe"}) {
        if (basalt::platform::file_size(candidate, size)) {
            rust_tui = candidate;
            break;
        }
    }
    if (!rust_tui.empty()) {
        basalt::platform::set_env("GRANITE_BASALT_ENGINE", exe);
        std::vector<std::string> args = {rust_tui};
        args.insert(args.end(), extra.begin(), extra.end());
        basalt::platform::exec_replacing(args);
        basalt::log::error("basalt --ui", "cannot run %s: %s", rust_tui.c_str(), std::strerror(errno));
        return 1;
    }
    std::string script;
    for (const std::string& candidate : {
             exe_dir + "/tui/granite_basalt_tui.py",       // bundled beside the binaries (build scripts copy it here)
             root + "/tui/granite_basalt_tui.py",          // repository / install root layout
             root + "/tools/tui/granite_basalt_tui.py"}) {
        if (basalt::platform::file_size(candidate, size)) {
            script = candidate;
            break;
        }
    }
    if (script.empty()) {
        basalt::log::error("basalt --ui", "Granite-Basalt TUI not found (looked for granite-basalt-tui.exe / tui/granite_basalt_tui.py beside basalt.exe and under %s)", root.c_str());
        return 1;
    }
    std::string python = basalt::platform::python_interpreter(root);
    if (python.empty()) python = "python";
    basalt::platform::set_env("GRANITE_BASALT_ENGINE", exe);
    basalt::platform::set_env("PYTHONUTF8", "1");
    basalt::platform::set_env("PYTHONIOENCODING", "utf-8");
    std::vector<std::string> args = {python, script};
    args.insert(args.end(), extra.begin(), extra.end());
    basalt::platform::exec_replacing(args);
    basalt::log::error("basalt --ui", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace basalt::program::cli

