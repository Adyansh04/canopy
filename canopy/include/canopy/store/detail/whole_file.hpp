#ifndef CANOPY__STORE__DETAIL__WHOLE_FILE_HPP_
#define CANOPY__STORE__DETAIL__WHOLE_FILE_HPP_

/**
 * @file whole_file.hpp
 * @brief Files that a reader, or a crash, finds whole or as they were. Not part of the public API.
 */

#include <filesystem>
#include <string>
#include <string_view>

namespace canopy::detail
{

/**
 * @brief Writes @p contents to a temporary file and renames it over @p path.
 * @return Why it could not be written; empty when it was.
 */
[[nodiscard]] std::string writeWhole(const std::filesystem::path& path, std::string_view contents);

}  // namespace canopy::detail

#endif  // CANOPY__STORE__DETAIL__WHOLE_FILE_HPP_
