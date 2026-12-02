module RCCLLoader

using Libdl
export librccl, librccl_symbol

# Ok, let's find out where ROCm is 
const DEFAULT_ROCM_PATH = Ref{String}("/opt/rocm")

# Well, the user can point us to where it is 
if haskey(ENV, "ROCM_PATH")
    DEFAULT_ROCM_PATH[] = ENV["ROCM_PATH"]
end

const LIB_NAME = "librccl.so"
const librccl = Ref{String}("")

"""
    librccl_path -> Union{String, nothing}

Return the absolute path to `librccl.so` if it can be found. We look inside:
1. `\$RCCL_LIBRARY_PATH` if it exists
2. `\$ROCM_PATH/lib` 
3. `\$ROCM_PATH/lib64`
4. Let the system figure it out from `\$LD_LIBRARY_PATH`. 
"""
function librccl_path()

    # 1. RCCL_LIBRARY_PATH
    if haskey(ENV, "RCCL_LIBRARY_PATH")
        p = ENV["RCCL_LIBRARY_PATH"]
        isfile(p) && (return p)
    end

    # 2. Search inside ROCM_PATH 
    roots = [DEFAULT_ROCM_PATH[], joinpath(DEFAULT_ROCM_PATH[], "lib"), joinpath(DEFAULT_ROCM_PATH[], "lib64")]
    for r in roots
        candidate = joinpath(r, LIB_NAME)
        if isfile(candidate)
            return candidate
        end
    end

    # 3. Duck tape and prayers - Let the system figure it out 
    return LIB_NAME
end

"""
    is_available -> Bool 

Return `true` if I can load `librccl.so`, otherwise `false`. 
We also cache the result so that calling this in the same Julia session is quick.
"""
function is_available()
    lib = librccl_path()
    try
        handle = Libdl.dlopen(lib)
        Libdl.dlclose(handle)
        return true
    catch err
        @debug "RCCL library not found" exception = (err, catch_backtrace())
        return false
    end
end

const librccl_handle = Ref{Ptr{Cvoid}}(C_NULL)
const librccl_symbols = Dict{Symbol, Ptr{Cvoid}}()
const librccl_symbols_lock = ReentrantLock()

"""
    librccl_symbol(name::Symbol) -> Ptr{Cvoid}

Return the address of the function `name` in librccl, looked up on first use and cached.

The bindings call through these addresses because the library path is only known at runtime,
and Julia 1.13 rejects a ccall whose library is chosen at runtime (`@ccall librccl[].name(...)`).
"""
function librccl_symbol(name::Symbol)
    lock(librccl_symbols_lock) do
        get!(librccl_symbols, name) do
            if librccl_handle[] == C_NULL
                isempty(librccl[]) && error("Cannot find librccl.so; set ROCM_PATH or RCCL_LIBRARY_PATH")
                librccl_handle[] = Libdl.dlopen(librccl[])
            end
            Libdl.dlsym(librccl_handle[], name)
        end
    end
end

function __init__()
    if is_available()
        librccl[] = librccl_path()
    else
        @error "Cannot find librccl.so"
    end
end

end
