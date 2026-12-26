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
