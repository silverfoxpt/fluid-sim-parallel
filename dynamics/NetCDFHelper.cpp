#include "NetCDFHelper.h"

#include <filesystem>
#include <stdexcept>
#include <vector>

#include <netcdf>

void NetCDFHelper::WriteFullGridHistory(
    const FullGridHistory& history,
    const std::string& fileName,
    const std::string& directory
) {
    if (fileName.empty()) {
        throw std::invalid_argument("WriteFullGridHistory requires a non-empty file name.");
    }

    const auto& densitySnapshots = history.DensitySnapshots();
    const auto& velocitySnapshots = history.VelocitySnapshots();

    if (densitySnapshots.size() != velocitySnapshots.size()) {
        throw std::runtime_error("Density and velocity snapshot counts differ.");
    }

    const int timesteps = history.TimestepCount();
    if (timesteps != static_cast<int>(densitySnapshots.size())) {
        throw std::runtime_error("History timestep count does not match snapshot vectors.");
    }

    const int rows = history.GlobalRows();
    const int cols = history.GlobalCols();

    for (int t = 0; t < timesteps; ++t) {
        if (densitySnapshots[t].rows != rows || densitySnapshots[t].cols != cols) {
            throw std::runtime_error("Density snapshot dimensions are inconsistent.");
        }
        if (velocitySnapshots[t].rows != rows || velocitySnapshots[t].cols != cols) {
            throw std::runtime_error("Velocity snapshot dimensions are inconsistent.");
        }
    }

    std::filesystem::path outDir = directory.empty()
        ? std::filesystem::current_path()
        : std::filesystem::path(directory);

    std::filesystem::create_directories(outDir);
    const std::filesystem::path outPath = outDir / fileName;

    netCDF::NcFile file(outPath.string(), netCDF::NcFile::replace);

    auto timeDim = file.addDim("time");
    auto yDim = file.addDim("y", rows);
    auto xDim = file.addDim("x", cols);
    auto componentDim = file.addDim("component", 2);

    auto densityVar = file.addVar("density", netCDF::ncFloat, {timeDim, yDim, xDim});
    auto velocityVar = file.addVar("velocity", netCDF::ncFloat, {timeDim, yDim, xDim, componentDim});

    auto timeVar = file.addVar("time", netCDF::ncDouble, {timeDim});
    timeVar.putAtt("units", "seconds");
    timeVar.putAtt("long_name", "simulation time");

    std::vector<double> timeValues(static_cast<size_t>(timesteps));
    for (int t = 0; t < timesteps; ++t) {
        timeValues[static_cast<size_t>(t)] = static_cast<double>(t); // 1-second spacing
    }
    if (!timeValues.empty()) {
        timeVar.putVar(timeValues.data());
    }

    std::vector<float> velocityPacked(static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2U);

    for (int t = 0; t < timesteps; ++t) {
        const ValueField& density = densitySnapshots[static_cast<size_t>(t)];
        const VectorField& velocity = velocitySnapshots[static_cast<size_t>(t)];

        const std::vector<size_t> startDensity = {
            static_cast<size_t>(t),
            0U,
            0U
        };
        const std::vector<size_t> countDensity = {
            1U,
            static_cast<size_t>(rows),
            static_cast<size_t>(cols)
        };
        densityVar.putVar(startDensity, countDensity, density.valueField.data());

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                const size_t base = (static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(c)) * 2U;
                const Vec2 vec = velocity.GetVector(r, c);
                velocityPacked[base] = vec.x;
                velocityPacked[base + 1U] = vec.y;
            }
        }

        const std::vector<size_t> startVelocity = {
            static_cast<size_t>(t),
            0U,
            0U,
            0U
        };
        const std::vector<size_t> countVelocity = {
            1U,
            static_cast<size_t>(rows),
            static_cast<size_t>(cols),
            2U
        };
        velocityVar.putVar(startVelocity, countVelocity, velocityPacked.data());
    }
}
