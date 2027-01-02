# Code libraries: native code for a set of method instances, compiled ahead of time to run on
# the Julia runtime of the process that later loads it, with every reference to a Julia object
# left as a named slot for that process's loader to fill.

"""
    CodeLibraryTarget(triple, cpu, features)

The GPUCompiler target of [`compile_code_library`](@ref): CPU code that calls the Julia runtime
(allocation, exceptions, dynamic dispatch) and keeps its relocations for a loader
(`relocation_lowering = :patch`), with Julia's own methods (no overlays).
"""
struct CodeLibraryTarget <: GPUCompiler.AbstractCompilerTarget
    triple::String
    cpu::String
    features::String
end
struct CodeLibraryParams <: GPUCompiler.AbstractCompilerParams
    call_policy::Any # `nothing` or `compile_code_library`'s `call_policy`
    entries::Vector{Core.MethodInstance} # every method instance asked for, compiled in one job
    each::Bool # one function a job (`compile_code_library_each`): no callees in the module
end
CodeLibraryParams(call_policy, entries) = CodeLibraryParams(call_policy, entries, false)
module CodeLibraryRuntime end # (the code uses the Julia runtime, so there is no runtime library to link)

GPUCompiler.llvm_triple(t::CodeLibraryTarget) = t.triple
GPUCompiler.llvm_machine(t::CodeLibraryTarget) =
    LLVM.TargetMachine(LLVM.Target(; triple = t.triple), t.triple; t.cpu, t.features, reloc = LLVM.RelocMode.PIC)
GPUCompiler.dwarf_version(::CodeLibraryTarget) = VERSION >= v"1.14.0-DEV.3562" ? Int32(5) : Int32(4) # Match Julia's
GPUCompiler.uses_julia_runtime(::GPUCompiler.CompilerJob{CodeLibraryTarget}) = true
GPUCompiler.can_throw(::GPUCompiler.CompilerJob{CodeLibraryTarget}) = true
GPUCompiler.runtime_module(::GPUCompiler.CompilerJob{CodeLibraryTarget}) = CodeLibraryRuntime
GPUCompiler.relocation_lowering(::GPUCompiler.CompilerJob{CodeLibraryTarget}) = :patch
GPUCompiler.call_policy(job::GPUCompiler.CompilerJob{CodeLibraryTarget}) = job.config.params.call_policy
GPUCompiler.entry_sources(job::GPUCompiler.CompilerJob{CodeLibraryTarget}) = job.config.params.entries
GPUCompiler.emit_callees(job::GPUCompiler.CompilerJob{CodeLibraryTarget}) = !job.config.params.each
# every function Julia emits for the job is a code instance of the library, not only the entries
GPUCompiler.keep_compiled(::GPUCompiler.CompilerJob{CodeLibraryTarget}) = true
# Julia's own methods and nothing else: no overlay tables, not even GPUCompiler's empty one, so
# that inference records the edges Julia's would (an overlay table adds an edge per lookup, that
# no method was added to it), and the code can be bound into Julia's own cache
GPUCompiler.method_tables(@nospecialize(job::GPUCompiler.CompilerJob{CodeLibraryTarget})) = ()
GPUCompiler.method_table_view(@nospecialize(job::GPUCompiler.CompilerJob{CodeLibraryTarget})) =
    GPUCompiler.stack_method_tables(job.world)

"""
    CodeLibraryFunction

A function of a [`CodeLibrary`](@ref): the `mi` it is code for and the `ci` that inference made
for it (`rettype`, `exctype`, effects, `edges`), and the exported names of its two entry points:
`invoke`, Julia's `jl_fptr_t` form (boxed arguments), and `specfunc`, the specialized form, whose
`kind` is `:specsig` (unboxed arguments) or `:japi1` (boxed arguments).
"""
struct CodeLibraryFunction
    mi::Core.MethodInstance
    ci::Core.CodeInstance
    invoke::Union{String,Nothing}
    specfunc::Union{String,Nothing}
    kind::Symbol # :specsig, :japi1 or :none
end

"""
    CodeLibrary

What [`compile_code_library`](@ref) made: the `object` (the bytes of an object file), its
`functions` ([`CodeLibraryFunction`](@ref)s), and its `slots`: GPUCompiler's relocation records,
each the name of a word-sized global of the object and the target whose address belongs there
(`GPUCompiler.JuliaValueRef`, a Julia object, or `GPUCompiler.CGlobalRef`, the word at a C global
of the runtime), for the loading process to resolve. The slots of allocation pool offsets name
no real C global; resolve every slot with [`code_library_slot_word`](@ref).

`uses` has, for each global and function of the object, the functions whose code refers to it;
`returns`, for each method instance whose code left calls to dynamic dispatch with a result type
the `call_policy` vouched for, those calls' signatures and types. `image` has the method
instances whose code the library calls in the loading process's images instead of carrying it
(`image_code = :call`). [`save_code_library`](@ref)
writes both into the index, for the loading process's check.
"""
struct CodeLibrary
    triple::String
    object::Union{Vector{UInt8},Vector{Vector{UInt8}}} # one object, or one a function (`compile_code_library_each`)
    functions::Vector{CodeLibraryFunction}
    slots::Vector{GPUCompiler.Relocation}
    uses::Dict{String,Set{String}}
    returns::IdDict{Core.MethodInstance,Set{Tuple{Any,Any}}}
    image::Vector{Core.MethodInstance} # called in the loading process's images, not carried
end

"""
    compile_code_library(mis; target = StaticTarget(), prefix = "jl", finish_module = identity,
                         call_policy = nothing, image_code = :compile) -> CodeLibrary

Compile the method instances `mis`, and every function they call that Julia compiles with them,
into one object for `target`'s machine: native code that runs on the Julia runtime of the process
that loads it. Each function's entry points are exported as `\$(prefix)invoke_\$i` and
`\$(prefix)spec_\$i`, in the order of the [`CodeLibrary`](@ref)'s `functions`. Every Julia object
the code refers to is a slot, a global for the loader to fill.

`finish_module(mod)` can change the LLVM module before it is emitted (an entry point for a
shared library, say).

`call_policy`, a function `(caller, m, sig, rt) -> nothing | :dynamic | T | Some(value)` (see
`GPUCompiler.call_policy`), decides about calls that may reach the method `m`: as inferred, left
to dynamic dispatch (the loading process then runs its own method; its result `Any` or a type
`T` the policy vouches for), or answered with a constant.
For a library built on one system for another: `Sys.iswindows()` and the like answered for the
target, and the methods that read the system or are defined differently on each left to the
loading process. An entry in `mis` is compiled whatever the policy says.

`image_code`: what to do with a function whose code this Julia already has in an image (its
system image, or a package image), the same method instance with the same result type.
`:compile` (the default) carries it, so that the library has everything its functions call;
`:call` leaves it out, and the library calls the loading process's own code for it, through a
slot its loader fills (`ImageCode`). Where that process has no such code, the functions that call
it aren't bound. An image that differs on the target (another system's methods) only costs those.

The code is tied to the Julia version that compiles it: its runtime calls, object layouts and
code instances are those of this version.
"""
function compile_code_library(mis::AbstractVector{Core.MethodInstance};
        target::StaticTarget = StaticTarget(), prefix::AbstractString = "jl", finish_module = identity,
        call_policy = nothing, image_code::Symbol = :compile)
    image_code in (:compile, :call) || throw(ArgumentError("image_code is :compile or :call, not $(repr(image_code))"))
    m = target.machine
    # Julia's code generation makes the IR for the machine of `codegen_library_machine`; a
    # retargeted library's IR is then given the target's triple, and its object made by an `llc`
    # if Julia's LLVM has no code generator for the target
    cg = codegen_library_machine(target)
    gputarget = CodeLibraryTarget(cg.triple, cg.cpu, cg.features)
    # (no validation: GPUCompiler's checks are for code without the full runtime, which rejects dynamic
    # calls, runtime calls and the like; code for the Julia runtime may make them)
    isempty(mis) && error("No method instances to compile")
    entries = unique(collect(mis))
    # the result types the code relies on for the calls the policy left to dynamic dispatch, per
    # caller, for the loading process to check against its own methods
    returns = IdDict{Core.MethodInstance,Set{Tuple{Any,Any}}}()
    policy = call_policy === nothing ? nothing : function (caller, m, sig, rt)
        r = call_policy(caller, m, sig, rt)
        if r isa Type && r !== Any && caller isa Core.MethodInstance
            push!(get!(() -> Set{Tuple{Any,Any}}(), returns, caller), (sig, r))
        end
        return r
    end
    config = GPUCompiler.CompilerConfig(gputarget, CodeLibraryParams(policy, entries); kernel = false,
                                        entry_abi = :func, name = nothing, validate = false, libraries = false)
    fns = CodeLibraryFunction[]
    GPUCompiler.JuliaContext() do _
        # one job for all of them: one inference, and each callee compiled once
        job = GPUCompiler.CompilerJob(first(entries), config)
        mod, meta = GPUCompiler.compile(:llvm, job)
        relocs = meta.relocations
        ci_values_as_types!(mod, relocs, Dict{String,Any}())
        image = Core.MethodInstance[]
        image_targets = Dict{String,CodeLibraryLoader.ImageCode}()
        # in the order asked for, then the callees (`compiled` is a dictionary)
        order = Dict(mi => i for (i, mi) in enumerate(entries))
        compiled = sort!(collect(meta.compiled); by = p -> (get(order, p[1], typemax(Int)), string(p[1].specTypes)))
        for (cmi, c) in compiled
            f = c.func === nothing ? nothing : get(LLVM.functions(mod), c.func, nothing)
            s = c.specfunc === nothing ? nothing : get(LLVM.functions(mod), c.specfunc, nothing)
            f = f === nothing || isempty(LLVM.blocks(f)) ? nothing : f
            s = s === nothing || isempty(LLVM.blocks(s)) ? nothing : s
            f === nothing && s === nothing && continue
            kind = s === nothing ? :none : startswith(LLVM.name(s), "japi1_") ? :japi1 : :specsig
            if image_code === :call && in_image(cmi, c.ci, s, kind)
                # the loading process's own code: called through a slot, not carried, not bound
                push!(image, cmi)
                name = IMAGE_SLOT_PREFIX * string(length(image))
                image_targets[name] = CodeLibraryLoader.ImageCode(cmi, c.ci.rettype)
                image_thunk!(s, image_slot(mod, length(image)))
                LLVM.linkage!(s, LLVM.API.LLVMInternalLinkage)
                f === nothing || LLVM.linkage!(f, LLVM.API.LLVMInternalLinkage)
                continue
            end
            i = length(fns) + 1
            push!(fns, CodeLibraryFunction(cmi, c.ci, export_function!(f, "$(prefix)invoke_$i"),
                                           export_function!(s, "$(prefix)spec_$i"), kind))
        end
        job1 = job
        # `ccall`s whose C ABI Julia lowered for the build machine's architecture
        abi = c_abi_problems(fns, arch_of(cg.triple), arch_of(m.triple))
        isempty(abi) || error("Can't make a code library for $(m.triple):\n  " * join(abi, "\n  "))
        # lower the relocations to patchable slots: named, null-initialized globals
        GPUCompiler.prepare_execution!(job1, mod, relocs)
        windows = system_of(m.triple) === :windows
        for rec in relocs.records
            rec.kind === GPUCompiler.SlotSite || error("Unexpected relocation $(rec.kind) at $(rec.name)")
            windows && LLVM.dllstorage!(LLVM.globals(mod)[rec.name], LLVM.API.LLVMDLLExportStorageClass)
        end
        # allocation pool offsets: read from slots, so that the code allocates right on any machine
        pools = pool_offset_slots!(mod, windows)
        # the code of the loading process's images that the library calls
        append!(pools, image_slots!(mod, image_targets, windows))
        # and the offsets of thread-state fields that move between systems (`gc_state`, which
        # GC-safe `ccall`s set; `current_task` and the scheduler's fields after it)
        append!(pools, ptls_offset_slots!(mod, windows))
        # what Julia's code generation chose for this system, made the target's
        problems = adapt_to_system!(mod, system_of(Sys.MACHINE), system_of(m.triple))
        isempty(problems) || error("Can't make a code library for $(m.triple):\n  " * join(problems, "\n  "))
        windows && dll_entry!(mod)
        # the builtins the code generator calls (`__truncsfhf2`, for `Float16`): a Windows Julia
        # exports none of them by these names, which its JIT maps to its own; elsewhere the
        # loading process has them
        windows && add_builtins!(mod, m.triple)
        # the runtime's data that the code still reads directly (`jl_world_counter`, which
        # changes as Julia runs): on Windows, data of another DLL is reached through its
        # import table
        if windows
            for gv in LLVM.globals(mod)
                LLVM.isdeclaration(gv) && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLImportStorageClass)
            end
        end
        finish_module(mod)
        uses = referrers(mod)
        LLVM.verify(mod)
        obj = if is_retargeted(target)
            retarget!(mod, target)
            Vector{UInt8}(emit_object(mod, target))
        else
            GPUCompiler.with_llvm_machine(gputarget) do tm
                Vector{UInt8}(LLVM.emit(tm, mod, LLVM.API.LLVMObjectFile))
            end
        end
        return CodeLibrary(m.triple, obj, fns, sort!([relocs.records; pools]; by = r -> (r.name, r.offset)), uses, returns, image)
    end
end

# The machine that a code library's IR is made for: the target's, or for a retargeted target, the
# host's architecture on the target's system (Julia and GPUCompiler make choices by the system,
# such as exception personalities, which the target's must be)
function codegen_library_machine(target::StaticTarget)
    m = target.machine
    is_retargeted(target) || return m
    cg = codegen_machine(target)
    system_of(cg.triple) === system_of(m.triple) && return cg
    parts = split(m.triple, '-')
    return Machine(join([first(split(cg.triple, '-')); parts[2:end]], '-'), "", "")
end

function export_function!(f, name)
    f === nothing && return nothing
    LLVM.name!(f, name)
    LLVM.linkage!(f, LLVM.API.LLVMExternalLinkage)
    LLVM.visibility!(f, LLVM.API.LLVMDefaultVisibility)
    occursin("windows", LLVM.triple(LLVM.parent(f))) && LLVM.dllstorage!(f, LLVM.API.LLVMDLLExportStorageClass)
    return name
end
