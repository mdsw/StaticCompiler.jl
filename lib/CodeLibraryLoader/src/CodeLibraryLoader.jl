"""
    CodeLibraryLoader

Loads the code libraries that StaticCompiler's `compile_code_library` and `save_code_library`
make, into the Julia process that runs them: fills each library's slots with this process's
objects, checks that the code still fits this process (the methods it was compiled from, the
globals it read, the methods its calls reach), and binds each function that passes to a
`CodeInstance` in Julia's own cache, so that Julia runs the shipped code instead of compiling it.

Needs nothing but Julia: a program that ships code libraries depends on this package only, not on
StaticCompiler, GPUCompiler or LLVM.jl.

The main entry points are [`bind!`](@ref) (in a package's `__init__`, or for a library at a path),
[`bind_on_load!`](@ref) (bind again whenever a package is loaded) and [`isbound`](@ref).

The code is tied to the Julia version that compiled it: a library is loaded only by that version.
"""
module CodeLibraryLoader

using Libdl
using Serialization

export bind!, bind_on_load!, isbound, method_instances, save_checks

include("image.jl")
include("names.jl")
include("codec.jl")
include("fingerprints.jl")
include("index.jl")
include("thread_state.jl")
include("load.jl")
include("precompile.jl")

end
