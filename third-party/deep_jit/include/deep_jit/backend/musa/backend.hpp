#pragma once

#include <cstdio>
#include <filesystem>
#include <memory>
#include <optional>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include <deep_jit/backend/musa/device.hpp>
#include <deep_jit/backend/musa/kernel.hpp>
#include <deep_jit/backend/musa/options.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/runtime/runtime.hpp>
#include <deep_jit/utils/command.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/exception.hpp>
#include <deep_jit/utils/filesystem.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/json.hpp>
#include <deep_jit/utils/str.hpp>

namespace deep_jit {

class MUSA {
public:
    using Device = cuda::Device;
    using Kernel = cuda::Kernel;
    using CompilerOptions = cuda::CompilerOptions;
    using LaunchOptions = cuda::LaunchOptions;

    struct CompilerInfo {
        std::filesystem::path path;
        std::string version;

        [[nodiscard]] std::string get_hash() const {
            return hash::get_hex_digest(version);
        }

        [[nodiscard]] json to_json() const {
            return json::object_t {
                {"path", path.string()},
                {"version", version},
            };
        }
    };

    struct Toolkit {
        std::filesystem::path mcc;
        std::filesystem::path home;
    };

    Toolkit toolkit;
    CompilerInfo compiler_info;

    explicit MUSA(const Env& env)
        : toolkit(find_musa_toolkit(env)),
          compiler_info(get_compiler_info()) {}

    [[nodiscard]] CompilerInfo get_compiler_info() const {
        const auto version = call_external_command(toolkit.mcc.string() + " --version");

        // Should support arch-family
        std::smatch match;
        DJ_HOST_ASSERT(std::regex_search(version, match, std::regex(R"(mcc version (\d+)\.(\d+)(?:\.(\d+))?)")),
                       "failed to parse MUSA compiler version from:\n{}", version);
        return CompilerInfo {toolkit.mcc, version};
    }

    void compile(const std::string& source,
                 std::filesystem::path dir,
                 const Env& env,
                 const Config& config,
                 const CompilerOptions& options) const {
        // Release GIL to let other Python threads run
        [[maybe_unused]] GilScopedRelease gil_release;

        // Paths
        dir = std::filesystem::absolute(dir).lexically_normal();
        const auto source_path = dir / "kernel.cu";
        const auto cubin_path = dir / "kernel.cubin";
        const bool debug = env.get<bool>("JIT_DEBUG", false);
        const bool print_compiler_command = debug or env.get<bool>("JIT_PRINT_COMPILER_COMMAND", false);

        // Write source code
        write_file_sync(source_path, source);

        // Build the full command
        const auto make_command_args = [&](const std::filesystem::path& output_path,
                                           const bool assembly) {
            std::vector<std::string> args = {
                toolkit.mcc.string(),
                "-x",
                "musa",
                "--musa-path=" + toolkit.home.string(),
                source_path.string(),
            };
            if (assembly) {
                args.emplace_back("--musa-device-only");
                args.emplace_back("-S");
            } else {
                args.emplace_back("--musa-device-only");
            }
            args.emplace_back("-o");
            args.emplace_back(output_path.string());
            const auto option_flags = options.get_flags();
            args.insert(args.end(), option_flags.begin(), option_flags.end());
            for (const auto& include_dir: config.include_dirs) {
                const auto musa_include_dir = include_dir / "musa";
                if (std::filesystem::is_directory(musa_include_dir)) {
                    args.emplace_back("-I" + musa_include_dir.string());
                }
                args.emplace_back("-I" + include_dir.string());
            }
            return args;
        };

        const auto args = make_command_args(cubin_path, false);
        const auto command = str::join(args);

        // NOTES: change directory into a temporary empty directory to prevent same name include files
        const auto cd_command = "cd " + dir.string() + " && ";

        // Compile
        const auto compiler_output = call_external_command(cd_command + command, print_compiler_command);
        if (options.ptxas_verbose.value_or(false)) {
            std::fputs(compiler_output.c_str(), stdout);
            std::fflush(stdout);
        }
        DJ_HOST_ASSERT(not options.check_no_spills.value_or(false) or
                       not std::regex_search(compiler_output, std::regex(R"(spilled\s+to\s+local\s+memory)", std::regex::icase)),
                       "MUSA compiler reported register spills:\n{}",
                       compiler_output);
        DJ_HOST_ASSERT(not options.check_no_local_memory.value_or(false) or
                       not std::regex_search(compiler_output, std::regex(R"(local\s+memory\s+used)", std::regex::icase)),
                       "MUSA compiler reported local memory usage:\n{}",
                       compiler_output);
        DJ_HOST_ASSERT(std::filesystem::is_regular_file(cubin_path) and std::filesystem::file_size(cubin_path) != 0,
                       "MUSA compiler did not produce a valid kernel image: {}",
                       cubin_path.string());

        // Run post hook
        if (options.post_hook) {
            const auto hook_path = config.get_python_path(*options.post_hook);
            const auto hook_command = "cd " + dir.string() +
                                      " && python " + hook_path.string() + " " + cubin_path.string();
            call_external_command(hook_command, print_compiler_command);
        }

        const auto dump_assembly = [&](const std::filesystem::path& output_path) {
            const auto assembly_args = make_command_args(output_path, true);
            const auto assembly = call_external_command(cd_command + str::join(assembly_args), print_compiler_command);
            DJ_HOST_ASSERT(std::filesystem::is_regular_file(output_path) and std::filesystem::file_size(output_path) != 0,
                           "MUSA compiler did not produce assembly: {}",
                           output_path.string());
            return assembly;
        };

        // Dump PTX
        if (options.dump_ptx.value_or(false))
            dump_assembly(dir / "kernel.ptx");

        // Dump SASS
        if (options.dump_sass.value_or(false))
            dump_assembly(dir / "kernel.sass");

        // Write metadata
        const json metadata = json::object_t {
            {"command", command},
            {"config", config.to_json()},
            {"compiler_info", compiler_info.to_json()},
            {"compiler_options", options.to_json()},
        };
        write_file_sync(dir / "meta.json", metadata.dump());
    }

    [[nodiscard]] static std::shared_ptr<Kernel> load(const std::filesystem::path& dir, const Env& env) {
        return Kernel::load(dir, env);
    }

    static Toolkit find_musa_toolkit(const Env& env) {
        std::filesystem::path home_path;

        if (home_path.empty())
            home_path = get_env<std::string>("MUSA_HOME");
        if (home_path.empty())
            home_path = get_env<std::string>("MUSA_PATH");

        if (home_path.empty()) {
            try {
                auto path = call_external_command("which mcc");
                while (not path.empty() and (path.back() == '\r' or path.back() == '\n'))
                    path.pop_back();
                if (not path.empty())
                    home_path = std::filesystem::path(path).parent_path().parent_path();
            } catch (...) {}
        }

        if (home_path.empty() and std::filesystem::exists("/usr/local/musa"))
            home_path = "/usr/local/musa";

        // Canonicalize
        DJ_HOST_ASSERT(not home_path.empty() and std::filesystem::exists(home_path));
        home_path = std::filesystem::weakly_canonical(home_path);

        std::filesystem::path mcc;
        if (const auto path = env.get<std::string>("JIT_MCC_COMPILER"); path and not path->empty()) {
            mcc = std::filesystem::absolute(*path).lexically_normal();
        } else if (const auto path = env.get<std::string>("JIT_NVCC_COMPILER"); path and not path->empty()) {
            mcc = std::filesystem::absolute(*path).lexically_normal();
        } else {
            mcc = home_path / "bin/mcc";
        }
        DJ_HOST_ASSERT(is_executable(mcc), "MUSA compiler is not executable: {}", mcc.string());
        return Toolkit {std::move(mcc), std::move(home_path)};
    }
};

}  // namespace deep_jit
