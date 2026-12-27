# Code libraries (`compile_code_library`): code for Julia's runtime, with slots for a loader

struct CLPoint
    x::Float64
    y::Float64
end
cl_norm2(p::CLPoint) = p.x^2 + p.y^2
cl_alloc(n::Int) = sum(cl_norm2(CLPoint(i, -i)) for i in collect(1:n)) # allocates
cl_throw(n::Int) = n < 0 ? throw(ArgumentError("negative: $n")) : n # throws, interpolates

@testset "Code libraries" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    mis = [mi(cl_alloc, (Int,)), mi(cl_throw, (Int,))]
    ir = Ref("")
    lib = compile_code_library(mis; prefix = "cltest_", finish_module = mod -> (ir[] = string(mod)))
    @test lib isa CodeLibrary
    @test !isempty(lib.object)

    # the entries, and the functions they call, each once, with an exported entry point
    fmis = [f.mi for f in lib.functions]
    @test all(in(fmis), mis)
    @test allunique(fmis)
    @test all(f -> f.invoke !== nothing || f.specfunc !== nothing, lib.functions)
    @test all(f -> f.kind in (:specsig, :japi1, :none), lib.functions)
    @test [f.invoke for f in lib.functions if f.invoke !== nothing] ==
          ["cltest_invoke_$i" for (i, f) in enumerate(lib.functions) if f.invoke !== nothing]
    @test all(f -> f.ci.def === f.mi || Base.Compiler.get_ci_mi(f.ci) === f.mi, lib.functions)

    # slots: Julia objects (the types that are allocated and thrown) and the runtime's C globals
    values = [r.target.value for r in lib.slots if r.target isa StaticCompiler.GPUCompiler.JuliaValueRef]
    @test ArgumentError in values
    @test any(r -> r.target isa StaticCompiler.GPUCompiler.CGlobalRef, lib.slots)
    @test allunique(r.name for r in lib.slots)

    # allocation pool offsets are slots, filled from the loading process's Julia, never constants
    # from the build machine's thread state
    CGlobalRef = StaticCompiler.GPUCompiler.CGlobalRef
    pools = [r for r in lib.slots if r.target isa CGlobalRef && startswith(String(r.target.symbol), "jl_gc_pool_offset_")]
    @test !isempty(pools)
    @test occursin("@ijl_gc_small_alloc(", ir[])
    @test !occursin(r"@j?l?_?gc_small_alloc\(ptr [^,]+, i32 [0-9]", ir[])
    for r in pools
        osize = parse(Int, last(split(String(r.target.symbol), '_')))
        o = Ref{Cint}(0)
        @test code_library_slot_word(r.target) ==
              ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
        @test o[] == osize
    end
    @test_throws "no allocation pool for 17-byte" code_library_slot_word(CGlobalRef(:jl_gc_pool_offset_17))
    @test code_library_slot_word(CGlobalRef(:jl_nothing)) == UInt(ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), nothing))

    # the object defines the exported names (a loader finds them by name)
    path = joinpath(mktempdir(), "codelib.o")
    write(path, lib.object)
    syms = String(read(path)) # (the symbol names are in the object's string table)
    @test all(f -> f.invoke === nothing || occursin(f.invoke, syms), lib.functions)
    @test all(r -> occursin(r.name, syms), lib.slots)
end

# A code library for another system than the build machine's: Julia made the IR by the build
# machine's rules, and `compile_code_library` makes it the target's
cl_guarded(n::Int) = try cl_throw(n) catch; 0 end # an exception handler saves its context
# `memcmp`, which Windows' Julia looks up in msvcrt (`==` on two `String`s calls `jl_egal__unboxed`)
cl_compare(a::String, b::String) = Base._memcmp(a, b, min(sizeof(a), sizeof(b)))

@testset "Code libraries for another system" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    arch = Sys.ARCH === :aarch64 ? "aarch64" : "x86_64"
    host = StaticCompiler.system_of(Sys.MACHINE)
    triple = host === :windows ? "$arch-unknown-linux-gnu" : "$arch-w64-windows-gnu"
    target = StaticCompiler.system_of(triple)
    ir = Ref("")
    lib = compile_code_library([mi(cl_guarded, (Int,)), mi(cl_compare, (String, String))];
                               target = StaticTarget(triple), finish_module = mod -> (ir[] = string(mod)))
    @test !isempty(lib.object)
    setjmp, _ = StaticCompiler.SETJMP[target]
    @test occursin("@$setjmp(", ir[])
    other = [n for (s, (n, _)) in StaticCompiler.SETJMP if s !== target]
    @test !any(n -> occursin("@$n(", ir[]), other)
    @test !occursin(r"c\"msvcrt|ccalllib_msvcrt", ir[])
    # looked up in every library loaded, as the target's Julia does (`memcmp` isn't in macOS's executable)
    host === :windows && @test occursin(r"load_and_lookup\(ptr null, ", ir[])
    @test !occursin(r"load_and_lookup\(ptr nonnull null", ir[])
    target === :windows || @test !occursin("dllimport", ir[])

    # a call into a library that only the build machine's system has is refused
    if host === :windows
        cl_tick() = ccall((:GetTickCount, "kernel32"), UInt32, ())
        @test_throws "only windows has" compile_code_library([mi(cl_tick, ())]; target = StaticTarget(triple))
    end
end

# A code library for the other architecture (AArch64 from an x86-64 build machine, x86-64 from an
# AArch64 one): made by Julia's LLVM if it has the code generator, else retargeted and compiled by
# an `llc` of Julia's LLVM version (`CODELIBRARY_TEST_LLC`), else refused
@testset "Code libraries for another architecture" begin
    mi(f, tt) = StaticCompiler.GPUCompiler.methodinstance(typeof(f), Base.to_tuple_type(tt))
    llc = get(ENV, "CODELIBRARY_TEST_LLC", nothing)
    mis = [mi(cl_guarded, (Int,)), mi(cl_compare, (String, String))]
    # (the triple, the object's format, and the machine it says it is for)
    other = Sys.ARCH === :aarch64 ?
        [("x86_64-unknown-linux-gnu", :elf, 62), ("x86_64-w64-windows-gnu", :coff, 0x8664)] :
        [("aarch64-unknown-linux-gnu", :elf, 183), ("arm64-apple-macosx11.0.0", :macho, 0x0100000c)]
    for (triple, format, machine) in other
        target = StaticTarget(triple; llc)
        if !StaticCompiler.can_emit_object(target)
            @test_throws ArgumentError compile_code_library(mis; target)
            @info "No llc for $triple: set CODELIBRARY_TEST_LLC to test it"
            continue
        end
        lib = compile_code_library(mis; target, prefix = "clarch_")
        o = lib.object
        @test machine == (format === :elf ? Int(reinterpret(UInt16, o[19:20])[1]) :
                          format === :macho ? Int(reinterpret(UInt32, o[5:8])[1]) :
                          Int(reinterpret(UInt16, o[1:2])[1]))
        syms = String(copy(o))
        @test all(f -> f.invoke === nothing || occursin(f.invoke, syms), lib.functions)
        @test all(r -> occursin(r.name, syms), lib.slots)
    end
end
