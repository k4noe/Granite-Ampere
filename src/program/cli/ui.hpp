#pragma once

namespace basalt::program::cli {

// `basalt --ui [TUI args...]`: runs the Granite-Basalt terminal UI.
// Only returns on failure.
int ui_subcommand(int argc, char** argv);

}  // namespace basalt::program::cli
