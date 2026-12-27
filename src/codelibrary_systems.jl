# Code libraries for another system than the compiling one: Julia's code generation makes a few
# choices for the system it runs on, which a code library for another system has changed.

# The system of an LLVM triple, as far as code libraries tell them apart
function system_of(triple::AbstractString)
    occursin("windows", triple) || occursin("mingw", triple) ? :windows :
    occursin("darwin", triple) || occursin("apple", triple) || occursin("macos", triple) ? :macos :
    occursin("linux", triple) ? :linux : :other
end

# How each system's Julia saves the context of an exception handler: the function codegen calls,
# and whether it takes the `savemask` argument of `sigsetjmp` (Julia passes 0)
const SETJMP = Dict(:windows => ("ijl_setjmp", false), :linux => ("__sigsetjmp", true), :macos => ("sigsetjmp", true))

# The C libraries a system's Julia names in lazy `ccall`s of the C library's own functions
# (`memcmp`, ...): on Windows, Julia looks them up in `msvcrt`; elsewhere with no library name,
# which `jl_load_and_lookup` takes as every library loaded (`jl_RTLD_DEFAULT_handle`). The process
# itself (`JL_EXE_LIBNAME`) won't do: on macOS that handle searches the main executable only.
const HOST_C_LIBRARIES = Dict(:windows => ["msvcrt"], :linux => String[], :macos => String[])
# Libraries that only one system has: a lazy `ccall` into one is code for that system only
const SYSTEM_LIBRARIES = Dict(:windows => ["kernel32", "ntdll", "user32", "advapi32", "ws2_32", "shell32", "ole32", "ucrtbase"],
                              :linux => ["libc.so.6", "libpthread.so.0", "libdl.so.2", "libm.so.6"],
                              :macos => ["libSystem.B.dylib", "libSystem.dylib"])

"""
    adapt_to_system!(mod, host, target) -> problems

Change the choices that Julia's code generation made for the `host` system (`:windows`,
`:linux`, `:macos`) into those of the `target` system, in the module of a code library:
DLL storage classes, the function that saves an exception handler's context, and the C library
that lazy `ccall`s of the C library's own functions look in. Return what can't be changed, as
messages: calls into libraries that only the host's system has, say.
"""
function adapt_to_system!(mod::LLVM.Module, host::Symbol, target::Symbol)
    problems = String[]
    host === target && return problems
    # DLL storage classes are COFF's alone
    if target !== :windows
        for x in Iterators.flatten((LLVM.globals(mod), LLVM.functions(mod)))
            LLVM.dllstorage!(x, LLVM.API.LLVMDefaultStorageClass)
        end
    end
    adapt_setjmp!(mod, host, target, problems)
    adapt_ccall_libraries!(mod, host, target, problems)
    return problems
end

function adapt_setjmp!(mod::LLVM.Module, host::Symbol, target::Symbol, problems)
    haskey(SETJMP, host) && haskey(SETJMP, target) || return
    (from, from_mask), (to, to_mask) = SETJMP[host], SETJMP[target]
    old = get(LLVM.functions(mod), from, nothing)
    (old === nothing || isempty(LLVM.uses(old))) && return
    ptr, i32 = LLVM.PointerType(), LLVM.Int32Type()
    T = LLVM.FunctionType(i32, to_mask ? [ptr, i32] : [ptr])
    new = get(LLVM.functions(mod), to, nothing)
    new === nothing && (new = LLVM.Function(mod, to, T))
    push!(LLVM.function_attributes(new), LLVM.EnumAttribute("returns_twice", 0))
    for use in collect(LLVM.uses(old))
        call = LLVM.user(use)
        call isa LLVM.CallInst || (push!(problems, "$from is used other than by a call"); continue)
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(call))
            args = LLVM.Value[LLVM.arguments(call)[1]]
            to_mask && push!(args, LLVM.ConstantInt(i32, 0))
            c = LLVM.call!(builder, T, new, args)
            push!(LLVM.function_attributes(c), LLVM.EnumAttribute("returns_twice", 0))
            LLVM.replace_uses!(call, c)
            LLVM.erase!(call)
        end
    end
    isempty(LLVM.uses(old)) && LLVM.erase!(old)
end

# the string of a constant global (`c"msvcrt\00"`), or nothing
function constant_cstring(v)
    v isa LLVM.GlobalVariable || return nothing
    init = LLVM.initializer(v)
    (init isa LLVM.ConstantDataArray && LLVM.API.LLVMIsConstantString(init) != 0) || return nothing
    len = Ref{Csize_t}(0)
    p = LLVM.API.LLVMGetAsString(init, len)
    return rstrip(unsafe_string(Ptr{UInt8}(p), len[]), '\0')
end

function adapt_ccall_libraries!(mod::LLVM.Module, host::Symbol, target::Symbol, problems)
    for name in ("ijl_load_and_lookup", "jl_load_and_lookup")
        f = get(LLVM.functions(mod), name, nothing)
        f === nothing && continue
        for use in collect(LLVM.uses(f))
            call = LLVM.user(use)
            call isa LLVM.CallInst || continue
            lib = constant_cstring(LLVM.arguments(call)[1])
            lib === nothing && continue
            sym = something(constant_cstring(LLVM.arguments(call)[2]), "?")
            if lib in get(HOST_C_LIBRARIES, host, String[])
                libarg = LLVM.arguments(call)[1]
                LLVM.API.LLVMSetOperand(call, 0, LLVM.null(LLVM.PointerType()))
                # the argument was declared non-null; the name's string and the handle's name would
                # still say the build machine's library (the `julia.libname` attribute of Julia's
                # `jlplt_*_got` global stays: only Julia's own image linker reads it)
                LLVM.API.LLVMRemoveCallSiteEnumAttribute(call, 1, LLVM.API.LLVMGetEnumAttributeKindForName("nonnull", 7))
                libarg isa LLVM.GlobalVariable && isempty(LLVM.uses(libarg)) && LLVM.erase!(libarg)
                hnd = LLVM.arguments(call)[3]
                hnd isa LLVM.GlobalVariable && LLVM.name!(hnd, replace(LLVM.name(hnd), lib => "default"))
            elseif any(l -> lowercase(lib) == l || lowercase(lib) == l * ".dll", get(SYSTEM_LIBRARIES, host, String[]))
                push!(problems, "`$sym` is called in $lib, which only $(host) has")
            end
        end
    end
end
