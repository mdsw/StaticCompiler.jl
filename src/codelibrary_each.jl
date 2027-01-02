# Code libraries, one function at a time: each method instance is compiled in a job of its own,
# into a module of its own, as Julia's JIT compiles it. A call to another function of the
# library is left by Julia's code generator to a stub (`*_gfthunk`, which calls through
# `jl_invoke`); the stub is made a call to that function's exported code once it is compiled,
# or a call through an image slot to the loading process's own code. The callees are compiled
# first (depth first), so a caller knows what each of its callees became; a function that can't
# be compiled is left out alone, and its callers call it through `jl_invoke`, as the JIT would.
# Every module is emitted to an object of its own; `save_code_library` links them together.

# the body of `f` gone, with what only it reached
function clear_body!(f::LLVM.Function)
    blocks = collect(LLVM.blocks(f))
    for bb in blocks, inst in LLVM.instructions(bb)
        LLVM.value_type(inst) isa LLVM.VoidType || LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
    end
    for bb in blocks
        foreach(LLVM.erase!, reverse(collect(LLVM.instructions(bb))))
    end
    foreach(LLVM.erase!, blocks)
    LLVM.API.LLVMSetPersonalityFn(f, C_NULL)
    return f
end

# Make the stub `f` call `name`, a function of the library with the same signature.
# A call to another function of the library: made to its code directly, unless the loader
# skipped that function here -- then through Julia, as the stub did (`jl_invoke`: the JIT's code
# for it). The loader says so in the callee's flag, a byte every caller's module has, one in the
# library (weak), named for the callee (`SKIP_FLAG_PREFIX`).
const SKIP_FLAG_PREFIX = CodeLibraryLoader.SKIP_FLAG_PREFIX

function library_thunk!(f::LLVM.Function, name::String, cc)
    mod = LLVM.parent(f)
    ft = LLVM.function_type(f)
    decl = get(LLVM.functions(mod), name, nothing)
    if decl === nothing
        decl = LLVM.Function(mod, name, ft)
        LLVM.linkage!(decl, LLVM.API.LLVMExternalLinkage)
    end
    LLVM.function_type(decl) == ft || return false
    # the stub as it was: the call through Julia
    jit = LLVM.clone(f)
    LLVM.name!(jit, LLVM.name(f) * "_jit")
    LLVM.linkage!(jit, LLVM.API.LLVMInternalLinkage)
    LLVM.callconv!(jit, LLVM.callconv(f))
    flagname = SKIP_FLAG_PREFIX * name
    flag = get(LLVM.globals(mod), flagname, nothing)
    if flag === nothing
        flag = LLVM.GlobalVariable(mod, LLVM.Int8Type(), flagname)
        LLVM.initializer!(flag, LLVM.ConstantInt(LLVM.Int8Type(), 0))
        LLVM.linkage!(flag, LLVM.API.LLVMWeakODRLinkage)
    end
    clear_body!(f)
    params = collect(LLVM.parameters(f))
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        top = LLVM.BasicBlock(f, "thunk")
        direct = LLVM.BasicBlock(f, "library")
        slow = LLVM.BasicBlock(f, "julia")
        LLVM.position!(builder, LLVM.at_end(top))
        v = LLVM.load!(builder, LLVM.Int8Type(), flag)
        LLVM.br!(builder, LLVM.icmp!(builder, LLVM.API.LLVMIntEQ, v, LLVM.ConstantInt(LLVM.Int8Type(), 0)), direct, slow)
        for (bb, callee, c) in ((direct, decl, cc), (slow, jit, LLVM.callconv(f)))
            LLVM.position!(builder, LLVM.at_end(bb))
            call = LLVM.call!(builder, ft, callee, LLVM.Value[params...])
            LLVM.callconv!(call, c)
            for i in 0:length(params)
                copy_call_attributes!(call, f, i)
            end
            LLVM.return_type(ft) isa LLVM.VoidType ? LLVM.ret!(builder) : LLVM.ret!(builder, call)
        end
        LLVM.callconv!(decl, cc)
    end
    return true
end
const SKIP_FLAGS = Ref(Set{String}()) # the flags of the library being made

# Calls of a method instance Julia can't run as that instance -- a generated function whose
# generator can't be run for its (abstract) types -- made calls through dispatch
# (`jl_apply_generic`), as Julia's own code makes them: the build's inference, in some cases,
# names the instance (`jl_invoke`, in a function or in a stub's `tojlinvoke`). The instance's
# slot, then unused, goes, with its relocation. The instances, by slot: `values`.
const INVOKES = ("jl_invoke_target", "ijl_invoke", "jl_invoke")
function dispatch_uninvokable!(mod::LLVM.Module, relocs, values::Dict{String,Any})
    n = 0
    for f in LLVM.functions(mod), bb in LLVM.blocks(f), call in collect(LLVM.instructions(bb))
        call isa LLVM.CallInst || continue
        c = LLVM.called_operand(call)
        c isa LLVM.Function && LLVM.name(c) in INVOKES || continue
        ops = collect(LLVM.arguments(call))
        length(ops) == 4 && ops[4] isa LLVM.LoadInst || continue
        gv = LLVM.operands(ops[4])[1]
        gv isa LLVM.GlobalVariable || continue
        v = get(values, LLVM.name(gv), nothing)
        mi = v isa Core.CodeInstance ? v.def : v
        mi isa Core.ABIOverride && (mi = mi.def)
        mi isa Core.MethodInstance && !CodeLibraryLoader.invokable(mi) || continue
        ptr = LLVM.value_type(ops[1])
        ft = LLVM.FunctionType(LLVM.value_type(call), LLVM.LLVMType[ptr, LLVM.value_type(ops[2]), LLVM.value_type(ops[3])])
        apply = get(LLVM.functions(mod), "ijl_apply_generic", nothing)
        if apply === nothing
            apply = LLVM.Function(mod, "ijl_apply_generic", ft)
            LLVM.linkage!(apply, LLVM.API.LLVMExternalLinkage)
        end
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(call))
            new = LLVM.call!(builder, ft, apply, LLVM.Value[ops[1], ops[2], ops[3]])
            LLVM.replace_uses!(call, new)
        end
        LLVM.erase!(call)
        isempty(LLVM.uses(ops[4])) && LLVM.erase!(ops[4])
        if isempty(LLVM.uses(gv))
            name = LLVM.name(gv)
            LLVM.erase!(gv)
            filter!(r -> r.name != name, relocs.records)
            delete!(values, name)
        end
        n += 1
    end
    return n
end

# A code instance the code uses as a value, not as the target of `jl_invoke`. Julia 1.14's
# optimizer hands a task's entry (`Core._task(f, size, ci)`) and `Core.invoke(f, ci, args...)`
# the code instance it inferred; a library's names carry a method instance (what `jl_invoke`
# wants), and the loading process has no code instance of the build's. Both builtins take the
# argument types instead, to the same effect: such a slot is given those. (A slot that is both
# `jl_invoke`'s target and a value is split: a second slot for the value.)
function ci_values_as_types!(mod::LLVM.Module, relocs, values::Dict{String,Any})
    n, gone = 0, Set{String}()
    for rec in copy(relocs.records) # (records are added as it goes)
        rec.target isa GPUCompiler.JuliaValueRef || continue
        ci = rec.target.value
        ci isa Core.CodeInstance || continue
        gv = get(LLVM.globals(mod), rec.name, nothing)
        gv isa LLVM.GlobalVariable || continue
        invoke_only, used_as_value = LLVM.LoadInst[], LLVM.LoadInst[]
        for u in collect(LLVM.uses(gv))
            l = LLVM.user(u)
            l isa LLVM.LoadInst || continue
            value = false
            for lu in LLVM.uses(l)
                x = LLVM.user(lu)
                if x isa LLVM.StoreInst
                    value |= LLVM.operands(x)[1] == l
                elseif x isa LLVM.CallInst
                    c = LLVM.called_operand(x)
                    ops = collect(LLVM.arguments(x))
                    invoked = c isa LLVM.Function && LLVM.name(c) in INVOKES && length(ops) == 4 &&
                             ops[4] == l && !any(o -> o == l, ops[1:3])
                    value |= !invoked
                end
            end
            push!(value ? used_as_value : invoke_only, l)
        end
        isempty(used_as_value) && continue
        mi = Base.Compiler.get_ci_mi(ci)
        T = Base.tuple_type_tail(mi.specTypes)
        # a slot of the module that holds these types already (the module's own, or one made
        # here for another code instance): the loads go to it. (Two slots of one value would
        # both be named for it, and the second renamed apart by LLVM: never filled.)
        j = findfirst(r -> r.kind === GPUCompiler.SlotSite && r.name != rec.name &&
                           r.target isa GPUCompiler.JuliaValueRef && r.target.value === T, relocs.records)
        target = j === nothing ? nothing : get(LLVM.globals(mod), relocs.records[j].name, nothing)
        if isempty(invoke_only) && target === nothing
            i = findfirst(r -> r.name == rec.name && r.offset == rec.offset, relocs.records)
            relocs.records[i] = GPUCompiler.Relocation(rec.kind, rec.name, rec.offset, GPUCompiler.JuliaValueRef(T))
            values[rec.name] = T
        else
            if target === nothing
                name = rec.name * "_argtypes"
                target = LLVM.GlobalVariable(mod, LLVM.global_value_type(gv), name)
                LLVM.linkage!(target, LLVM.linkage(gv)) # (a declaration, as the slot is until lowered)
                GPUCompiler.add_relocation!(relocs, GPUCompiler.Relocation(GPUCompiler.SlotSite, name, 0,
                                                                           GPUCompiler.JuliaValueRef(T)))
                values[name] = T
            end
            for l in used_as_value
                LLVM.API.LLVMSetOperand(l, 0, target)
            end
            if isempty(invoke_only) # nothing loads this slot now
                if isempty(LLVM.uses(gv))
                    LLVM.erase!(gv)
                    push!(gone, rec.name)
                end
            end
        end
        n += 1
    end
    isempty(gone) || filter!(r -> !(r.name in gone), relocs.records)
    foreach(g -> delete!(values, g), gone)
    return n
end

# the code instance a `*_gfthunk` stub invokes: the one whose slot it (or the `tojlinvoke`
# function it calls) loads
function thunk_target(f::LLVM.Function, values::Dict{String,Any})
    found = Any[]
    function scan(g)
        for bb in LLVM.blocks(g), inst in LLVM.instructions(bb)
            for op in LLVM.operands(inst)
                op isa LLVM.GlobalVariable || continue
                v = get(values, LLVM.name(op), nothing)
                v isa Core.CodeInstance && !any(x -> x === v, found) && push!(found, v)
            end
        end
    end
    scan(f)
    for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
        inst isa LLVM.CallInst || continue
        c = LLVM.called_operand(inst)
        c isa LLVM.Function && startswith(LLVM.name(c), "tojlinvoke") && !LLVM.isdeclaration(c) && scan(c)
    end
    return length(found) == 1 ? found[1] : nothing
end

# Before optimization: the stubs keep the signatures of the functions they stand for (the
# optimizer would change an internal function's, dropping arguments and results it sees no
# use of), and stay calls, to be made calls to the library's code or the image's afterwards.
function GPUCompiler.finish_module!(@nospecialize(job::GPUCompiler.CompilerJob{CodeLibraryTarget}),
                                    mod::LLVM.Module, entry::LLVM.Function)
    job.config.params.each || return entry
    for f in LLVM.functions(mod)
        endswith(LLVM.name(f), "_gfthunk") && !LLVM.isdeclaration(f) || continue
        LLVM.linkage!(f, LLVM.API.LLVMExternalLinkage)
        LLVM.visibility!(f, LLVM.API.LLVMHiddenVisibility)
        push!(LLVM.function_attributes(f), LLVM.EnumAttribute("noinline"))
        # its signature as Julia made it, if it is the callee's own (`stub_has_specsig`): the
        # optimizer may still change it (a result only partly used, say), and a stub whose
        # signature changed can't stand for Julia's code
        stub_has_specsig(f) &&
            push!(LLVM.function_attributes(f), LLVM.StringAttribute(STUB_SIG, string(LLVM.function_type(f))))
    end
    return entry
end

const STUB_SIG = "codelibrary-stub-signature"

# whether a stub still has the callee's own signature, as it had before the optimizer ran
function stub_keeps_specsig(f::LLVM.Function)
    for a in LLVM.function_attributes(f)
        a isa LLVM.StringAttribute && LLVM.kind(a) == STUB_SIG || continue
        return LLVM.value(a) == string(LLVM.function_type(f))
    end
    return false
end

# a stub, once it is what it stands for: the module's own again
function internal_stub!(f::LLVM.Function)
    LLVM.linkage!(f, LLVM.API.LLVMInternalLinkage)
    LLVM.visibility!(f, LLVM.API.LLVMDefaultVisibility)
    return f
end

# whether a stub has the signature of the function it stands for: not for a result of a
# small union, which Julia's function returns in memory its caller gives (`union_bytes_return`)
# and the stub, boxed
function stub_has_specsig(f::LLVM.Function)
    rt = LLVM.return_type(LLVM.function_type(f))
    rt isa LLVM.StructType || return true
    ps = collect(LLVM.parameters(f))
    return !isempty(ps) && LLVM.name(first(ps)) == "union_bytes_return"
end

# The object of the table of names of a Windows library (`jl_symbol_table`, see
# CodeLibraryLoader's `libsym`): a DLL exports at most 65535 names, which a library of a
# function a module can pass
function symbol_table_object(gputarget, target, triple, names::Vector{String})
    GPUCompiler.JuliaContext() do _
        mod = LLVM.Module("jl_symbol_table")
        LLVM.triple!(mod, triple)
        ptr = LLVM.PointerType()
        entries = LLVM.Constant[]
        for (i, n) in enumerate(names)
            sym = LLVM.GlobalVariable(mod, LLVM.Int8Type(), n)
            LLVM.linkage!(sym, LLVM.API.LLVMExternalLinkage)
            str = LLVM.ConstantDataArray(Vector{UInt8}(codeunits(n * "\0")))
            gs = LLVM.GlobalVariable(mod, LLVM.value_type(str), "jl_symbol_name_$i")
            LLVM.initializer!(gs, str); LLVM.linkage!(gs, LLVM.API.LLVMPrivateLinkage); LLVM.constant!(gs, true)
            push!(entries, gs, sym)
        end
        push!(entries, LLVM.null(ptr), LLVM.null(ptr))
        init = LLVM.ConstantArray(ptr, entries)
        t = LLVM.GlobalVariable(mod, LLVM.value_type(init), "jl_symbol_table")
        LLVM.initializer!(t, init); LLVM.constant!(t, true)
        LLVM.dllstorage!(t, LLVM.API.LLVMDLLExportStorageClass)
        obj = if is_retargeted(target)
            retarget!(mod, target)
            Vector{UInt8}(emit_object(mod, target))
        else
            GPUCompiler.with_llvm_machine(gputarget) do tm
                Vector{UInt8}(LLVM.emit(tm, mod, LLVM.API.LLVMObjectFile))
            end
        end
        LLVM.dispose(mod)
        obj
    end
end

# what a slot holds, as a key that's the same for the same object in every module of a build
slot_key(t::GPUCompiler.JuliaValueRef) = "v" * string(objectid(t.value); base = 62) * ":" * string(typeof(t.value))
slot_key(t::GPUCompiler.CGlobalRef) = "c" * string(t.symbol) * "@" * something(t.library, "") * "+" * string(t.offset)
slot_key(t) = "?" * repr(t)

# what a function of the library became
struct EachDone
    index::Int     # in the library's functions
    rettype::Any
    spec::Union{String,Nothing}
    spectype::Any  # its specialized entry point's LLVM type, for a caller's stub to match
    cc::Any
end

"""
    compile_code_library_each(mis; target = StaticTarget(), prefix = "jl", finish_module = identity,
                              call_policy = nothing, image_code = :call, failed = (mi, e) -> nothing,
                              progress = nothing) -> CodeLibrary

[`compile_code_library`](@ref), one function at a time: the same library, from a job and a
module for each function, so that time and memory grow with the number of functions, not
faster, and a function that can't be compiled costs only itself (`failed(mi, e)` is told of it;
its callers call it through `jl_invoke`). The `CodeLibrary`'s `object` is the list of objects.
"""
function compile_code_library_each(mis::AbstractVector{Core.MethodInstance};
        target::StaticTarget = StaticTarget(), prefix::AbstractString = "jl", finish_module = identity,
        call_policy = nothing, image_code::Symbol = :call, failed = (mi, e) -> nothing, progress = nothing)
    image_code in (:compile, :call) || throw(ArgumentError("image_code is :compile or :call, not $(repr(image_code))"))
    m = target.machine
    cg = codegen_library_machine(target)
    gputarget = CodeLibraryTarget(cg.triple, cg.cpu, cg.features)
    isempty(mis) && error("No method instances to compile")
    entries = unique(collect(mis))
    returns = IdDict{Core.MethodInstance,Set{Tuple{Any,Any}}}()
    policy = call_policy === nothing ? nothing : function (caller, m, sig, rt)
        r = call_policy(caller, m, sig, rt)
        if r isa Type && r !== Any && caller isa Core.MethodInstance
            push!(get!(() -> Set{Tuple{Any,Any}}(), returns, caller), (sig, r))
        end
        return r
    end
    windows = system_of(m.triple) === :windows
    fns = CodeLibraryFunction[]
    objects = Vector{UInt8}[]
    slots = GPUCompiler.Relocation[]
    uses = Dict{String,Set{String}}()
    image = Core.MethodInstance[]
    image_ix = IdDict{Core.MethodInstance,Int}()
    state = IdDict{Core.MethodInstance,Any}() # :active, :failed, :image or an EachDone
    slot_names = Dict{Tuple{String,Vector{Tuple{Int,String}}},String}() # what a slot holds => its name
    SKIP_FLAGS[] = Set{String}()
    nmod = Ref(0)
    t0 = time()
    phase = Dict{Symbol,Float64}()
    tick = Ref(0.0)
    slow = Tuple{Float64,String}[]
    lap!(p) = (t = time(); phase[p] = get(phase, p, 0.0) + t - tick[]; tick[] = t)

    image_index(cmi) = get!(image_ix, cmi) do
        push!(image, cmi)
        length(image)
    end
    sysimage_has(cmi, rettype) = image_code === :call &&
        CodeLibraryLoader.native_code_instance(cmi, rettype; from = :sysimage) !== nothing

    # one configuration for every job: it keys GPUCompiler's caches, inference's among them,
    # so that what one job inferred the next finds
    config = GPUCompiler.CompilerConfig(gputarget, CodeLibraryParams(policy, Core.MethodInstance[], true);
        kernel = false, entry_abi = :func, name = nothing, validate = false, libraries = false)

    function visit(mi::Core.MethodInstance)
        haskey(state, mi) && return
        state[mi] = :active
        k = (nmod[] += 1)
        mod = nothing
        try
            job = GPUCompiler.CompilerJob(mi, config)
            tick[] = time()
            mod, meta = GPUCompiler.compile(:llvm, job)
            dt = time() - tick[]
            dt > 2 && (push!(slow, (dt, string(mi.specTypes))); progress === nothing ||
                progress("slow: $(round(dt; digits = 1)) s for $(mi.specTypes)"))
            lap!(:llvm)
            c = get(meta.compiled, mi, nothing)
            c === nothing && error("no code for $(mi.specTypes)")
            f = c.func === nothing ? nothing : get(LLVM.functions(mod), c.func, nothing)
            s = c.specfunc === nothing ? nothing : get(LLVM.functions(mod), c.specfunc, nothing)
            f = f === nothing || isempty(LLVM.blocks(f)) ? nothing : f
            s = s === nothing || isempty(LLVM.blocks(s)) ? nothing : s
            (f === nothing && s === nothing) && error("no code for $(mi.specTypes)")
            kind = s === nothing ? :none : startswith(LLVM.name(s), "japi1_") ? :japi1 : :specsig
            if image_code === :call && in_image(mi, c.ci, s, kind)
                image_index(mi)
                state[mi] = :image
                LLVM.dispose(mod)
                return
            end
            relocs = meta.relocations
            values = Dict{String,Any}(r.name => r.target.value for r in relocs.records
                                      if r.target isa GPUCompiler.JuliaValueRef)
            dispatch_uninvokable!(mod, relocs, values)
            ci_values_as_types!(mod, relocs, values)
            # the callees, first; then the stubs that call them
            stubs = [(g, thunk_target(g, values)) for g in LLVM.functions(mod)
                     if endswith(LLVM.name(g), "_gfthunk") && !LLVM.isdeclaration(g)]
            image_targets = Dict{String,CodeLibraryLoader.ImageCode}()
            foreach(internal_stub! ∘ first, stubs)
            for (g, ci) in stubs
                ci === nothing && continue
                cmi = ci.def isa Core.MethodInstance ? ci.def : ci.def.def
                cmi isa Core.MethodInstance || continue
                if !haskey(state, cmi) && sysimage_has(cmi, ci.rettype)
                    image_index(cmi)
                    state[cmi] = :image
                end
                haskey(state, cmi) || (lap!(:stubs); visit(cmi); tick[] = time())
                st = state[cmi]
                if st === :image && sysimage_has(cmi, ci.rettype) && stub_keeps_specsig(g)
                    i = image_index(cmi)
                    name = IMAGE_SLOT_PREFIX * string(i)
                    image_targets[name] = CodeLibraryLoader.ImageCode(cmi, ci.rettype)
                    gv = get(LLVM.globals(mod), name, nothing)
                    image_thunk!(g, gv === nothing ? image_slot(mod, i) : gv)
                elseif st isa EachDone && st.spec !== nothing && st.rettype === ci.rettype &&
                       st.spectype == LLVM.function_type(g)
                    library_thunk!(g, st.spec, st.cc)
                end
            end
            lap!(:stubs)
            # its own entry points, exported
            i = length(fns) + 1
            fn = CodeLibraryFunction(mi, c.ci, export_function!(f, "$(prefix)invoke_$i"),
                                     export_function!(s, "$(prefix)spec_$i"), kind)
            abi = c_abi_problems([fn], arch_of(cg.triple), arch_of(m.triple))
            isempty(abi) || error("Can't make a code library for $(m.triple):\n  " * join(abi, "\n  "))
            GPUCompiler.prepare_execution!(job, mod, relocs)
            # the slots of this module: named for it, as other modules have slots of the same names
            # The slots of this module, named for what they hold: the modules that refer to the
            # same object (or the same word of the runtime) have the same slot, which the linker
            # keeps once (weak, in a COMDAT on Windows), and the loader fills once.
            contents = Dict{String,Vector{Tuple{Int,String}}}()
            for rec in relocs.records
                rec.kind === GPUCompiler.SlotSite || error("Unexpected relocation $(rec.kind) at $(rec.name)")
                push!(get!(() -> Tuple{Int,String}[], contents, rec.name), (rec.offset, slot_key(rec.target)))
            end
            renamed = Dict{String,String}()
            for (name, ks) in contents
                gv = LLVM.globals(mod)[name]
                key = (string(LLVM.global_value_type(gv)), sort!(ks))
                n = get!(() -> "jlslot_$(length(slot_names) + 1)", slot_names, key)
                LLVM.name!(gv, n)
                LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
                renamed[name] = n
            end
            recs = GPUCompiler.Relocation[GPUCompiler.Relocation(r.kind, renamed[r.name], r.offset, r.target)
                                          for r in relocs.records]
            # (on Windows nothing is exported: the library's table of names has it all)
            append!(recs, pool_offset_slots!(mod, false))
            append!(recs, image_slots!(mod, image_targets, false))
            append!(recs, ptls_offset_slots!(mod, false))
            if windows
                for g in (f, s)
                    g === nothing || LLVM.dllstorage!(g, LLVM.API.LLVMDefaultStorageClass)
                end
            end
            lap!(:lower)
            problems = adapt_to_system!(mod, system_of(Sys.MACHINE), system_of(m.triple))
            isempty(problems) || error("Can't make a code library for $(m.triple):\n  " * join(problems, "\n  "))
            (windows && isempty(objects)) && dll_entry!(mod)
            lap!(:adapt)
            windows && add_builtins!(mod, m.triple)
            # (the probe of the stack, the only builtin that is assembly, can't be weak: the
            # first module has it)
            windows && !isempty(objects) && empty!(mod.inline_asm)
            lap!(:builtins)
            if windows
                for gv in LLVM.globals(mod)
                    LLVM.isdeclaration(gv) && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLImportStorageClass)
                end
            end
            finish_module(mod)
            # the module's own names, made its own: its stubs and other internal functions have
            # the same names in other modules
            for g in [collect(LLVM.functions(mod)); collect(LLVM.globals(mod))]
                LLVM.isdeclaration(g) && continue
                LLVM.linkage(g) in (LLVM.API.LLVMInternalLinkage, LLVM.API.LLVMPrivateLinkage) || continue
                LLVM.name!(g, "m$(k)_" * LLVM.name(g))
            end
            # (on Windows a weak definition is one of the library's only in a COMDAT)
            if windows
                for g in [collect(LLVM.functions(mod)); collect(LLVM.globals(mod))]
                    LLVM.isdeclaration(g) && continue
                    LLVM.linkage(g) in (LLVM.API.LLVMWeakODRLinkage, LLVM.API.LLVMLinkOnceODRLinkage,
                                        LLVM.API.LLVMWeakAnyLinkage, LLVM.API.LLVMLinkOnceAnyLinkage) || continue
                    g.comdat === nothing && (g.comdat = LLVM.Comdat(mod, LLVM.name(g)))
                end
            end
            refs = referrers(mod)
            # (and the library functions of other modules that this one calls)
            for g in LLVM.functions(mod)
                LLVM.isdeclaration(g) && startswith(LLVM.name(g), prefix) || continue
                us = Set{String}(LLVM.name(LLVM.parent(LLVM.parent(LLVM.user(u)))) for u in LLVM.uses(g)
                                 if LLVM.user(u) isa LLVM.Instruction)
                refs[LLVM.name(g)] = us
            end
            lap!(:refs)
            LLVM.verify(mod)
            lap!(:verify)
            obj = if is_retargeted(target)
                retarget!(mod, target)
                Vector{UInt8}(emit_object(mod, target))
            else
                Vector{UInt8}(LLVM.emit(machine[], mod, LLVM.API.LLVMObjectFile))
            end
            lap!(:emit)
            spectype = s === nothing ? nothing : LLVM.function_type(s)
            cc = s === nothing ? nothing : LLVM.callconv(s)
            # (the flags this module has: it made it, so the library has them)
            flags = [LLVM.name(g) for g in LLVM.globals(mod) if startswith(LLVM.name(g), SKIP_FLAG_PREFIX)]
            LLVM.dispose(mod)
            mod = nothing
            push!(fns, fn)
            push!(objects, obj)
            union!(SKIP_FLAGS[], flags)
            append!(slots, recs)
            for (n, us) in refs
                union!(get!(() -> Set{String}(), uses, n), us)
            end
            state[mi] = EachDone(i, c.ci.rettype, fn.specfunc, spectype, cc)
            progress === nothing || length(fns) % 100 == 0 &&
                progress("$(length(fns)) functions compiled ($(round(time() - t0; digits = 1)) s)")
        catch e
            mod === nothing || LLVM.dispose(mod)
            state[mi] = :failed
            failed(mi, e)
        end
        return
    end

    # (one machine to emit every object: making one is a good part of a small function's time)
    machine = Ref{Any}(nothing)
    GPUCompiler.JuliaContext() do _
        is_retargeted(target) || (machine[] = GPUCompiler.llvm_machine(gputarget))
        try
            foreach(visit, entries)
        finally
            machine[] === nothing || LLVM.dispose(machine[])
        end
    end
    progress === nothing || progress("phases: " * join(["$k $(round(v; digits = 1)) s" for (k, v) in sort!(collect(phase); by = last, rev = true)], ", "))
    isempty(fns) && error("No function of the library could be compiled")
    # a slot that several modules have (weak, one in the library): once
    seen = Set{Tuple{String,Int}}()
    slots = [r for r in sort!(slots; by = r -> (r.name, r.offset)) if !((r.name, r.offset) in seen) && (push!(seen, (r.name, r.offset)); true)]
    windows && push!(objects, symbol_table_object(gputarget, target, m.triple,
        unique!([[r.name for r in slots]; [n for f in fns for n in (f.invoke, f.specfunc) if n !== nothing];
                 sort!(collect(SKIP_FLAGS[]))])))
    return CodeLibrary(m.triple, objects, fns, slots, uses, returns, image)
end
