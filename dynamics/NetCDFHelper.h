#ifndef _NETCDF_HELPER_H_
#define _NETCDF_HELPER_H_

#include <string>

#include "FullGridHistory.h"

class NetCDFHelper {
    public:
        static void WriteFullGridHistory(
            const FullGridHistory& history,
            const std::string& fileName,
            const std::string& directory = ""
        );
};

#endif
