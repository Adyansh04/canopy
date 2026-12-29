/**
 * @file whole_file.cpp
 * @brief Writing a file through a temporary one.
 */

#include "canopy/store/detail/whole_file.hpp"

#include <fstream>
#include <system_error>

namespace canopy::detail
{

std::string writeWhole(const std::filesystem::path& path, std::string_view contents)
{
    const std::filesystem::path temporary = path.string() + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
        if (!out)
        {
            return "cannot write " + temporary.string();
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    return error ? "cannot replace " + path.string() + ": " + error.message() : std::string{};
}

}  // namespace canopy::detail
