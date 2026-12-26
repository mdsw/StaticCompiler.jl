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
    lib = compile_code_library(mis; prefix = "cltest_")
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
cl_compare(a::String, b::String) = a == b # `memcmp`, which Windows' Julia looks up in msvcrt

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
    @test !occursin("msvcrt", ir[])
    target === :windows || @test !occursin("dllimport", ir[])

    # a call into a library that only the build machine's system has is refused
    if host === :windows
        cl_tick() = ccall((:GetTickCount, "kernel32"), UInt32, ())
        @test_throws "only windows has" compile_code_library([mi(cl_tick, ())]; target = StaticTarget(triple))
    end
end
