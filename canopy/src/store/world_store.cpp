/**
 * @file world_store.cpp
 * @brief A saved world's folder: its stamp, the lock writers and editors share, and setting one aside.
 */

#include "canopy/store/world_store.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <ctime>
#include <filesystem>

namespace canopy
{

std::optional<WorldStamp> worldStamp(const std::string& directory)
{
    struct stat info
    {
    };
    if (::stat((std::filesystem::path(directory) / "world.yaml").c_str(), &info) != 0)
    {
        return std::nullopt;
    }
    return WorldStamp{ static_cast<std::uint64_t>(info.st_ino),
                       (static_cast<std::int64_t>(info.st_mtim.tv_sec) * 1000000000) +
                           info.st_mtim.tv_nsec };
}

WorldLock::WorldLock(const std::string& directory, bool exclusive)
{
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    const std::string path = (std::filesystem::path(directory) / ".lock").string();
    // Read-only when another user made it: flock needs no write access.
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd_ < 0)
    {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    if (fd_ >= 0)
    {
        ::flock(fd_, exclusive ? LOCK_EX : LOCK_SH);
    }
}

WorldLock::~WorldLock()
{
    if (fd_ >= 0)
    {
        ::flock(fd_, LOCK_UN);
        ::close(fd_);
    }
}

std::string setAsideWorld(const std::string& directory, std::string& aside, bool with_views)
{
    const std::filesystem::path root(directory);
    const std::filesystem::path to = root / ("unfit-" + std::to_string(std::time(nullptr)));
    std::error_code             error;
    std::filesystem::create_directories(to, error);
    if (error)
    {
        return "cannot create " + to.string() + ": " + error.message();
    }
    for (const char* name : { "world.yaml",
                              "edits.log",
                              "objects.bin",
                              "coverage.bin",
                              "map.pgm",
                              "map.yaml",
                              "floor_plan.pgm",
                              "floor_plan.yaml",
                              "semantic_map.png",
                              "wall_hits.png",
                              "scene_graph.json",
                              "crops",
                              "views" })
    {
        const bool stays = !with_views && std::string_view(name) == "views";
        if (!stays && std::filesystem::exists(root / name))
        {
            std::filesystem::rename(root / name, to / name, error);
            if (error)
            {
                return "cannot move " + (root / name).string() + ": " + error.message();
            }
        }
    }
    aside = to.string();
    return {};
}

}  // namespace canopy
