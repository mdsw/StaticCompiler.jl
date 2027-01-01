# The binary format of the values a code library's index holds (names, signatures, function
# data), written by the build and read by the loader at a program's start. The reading side
# calls no generic function on a value of unknown type: such code relies on the methods of the
# moment, and is thrown out as packages add methods. Objects are made with the runtime's own
# functions (`jl_new_bits`, `jl_new_structv`, `jl_alloc_array_1d`, ...), and types by name, as
# Serialization finds them.
#
# A value of a known concrete type is written as its data alone: a bits value as its bytes, a
# `String` as its length and bytes, a `Symbol` as a reference to the value's table of symbols, a
# `Vector` as its length and elements (the bytes, for bits elements), a tuple or named tuple field
# by field. A value of any type is written with a tag: a few kinds of their own (below), types as
# described, and any other value of a plain type (`plain`) as its type and its data. Anything else
# (a copy of a `Dict`, say) goes through Serialization, which is then called dynamically.
#
# Within one value, symbols, modules, type names and types are written once, and then by number
# (the order they were first written in, on both sides). Numbers and lengths are unsigned LEB128.

const T_NOTHING = 0x00
const T_TRUE = 0x01
const T_FALSE = 0x02
const T_SYM = 0x03
const T_STR = 0x04
const T_INT = 0x05      # an `Int64`, zigzag LEB128
const T_I32 = 0x06      # an `Int32`, zigzag LEB128
const T_TYPED = 0x07    # a value of a plain type: the type, then its data
const T_MODULE = 0x08
const T_SVEC = 0x09
const T_DATATYPE = 0x10 # type name, then 0 (the type its name is bound to) or 1 + the parameters
const T_WRAPPER = 0x11  # a type's `UnionAll` wrapper: type name
const T_UNION = 0x12
const T_UNIONALL = 0x13 # its variable (`T_TVAR` or `T_TVARREF`), then the body
const T_TVAR = 0x14     # a type variable, defined: name, lower, upper bound
const T_TVARREF = 0x15  # a type variable defined before in the same value, by number
const T_VARARG = 0x16
const T_BOTTOM = 0x17
const T_TYPEEQ = 0x18   # `Type{T}` (in Julia 1.14 an object of its own kind, not a `DataType`): T
const T_TYPEREF = 0x19  # a type written before in the same value, by number
const T_SER = 0x20      # through Serialization: length, bytes

const TYPEEQ = typeof(Type{Int})

# whether values of type `T` are written as their data alone (see above)
plain(@nospecialize T) = T isa DataType && (T === String || T === Symbol || isbitstype(T) ||
                                            (T <: Vector && T !== Vector) ||
                                            ((T <: Tuple || T <: NamedTuple) && isconcretetype(T)))

# --- writing (the build) -----------------------------------------------------------------------

mutable struct Writer
    io::IOBuffer
    tvars::IdDict{TypeVar,Int} # (each defined once, as types are reused: they hold variables)
    syms::Dict{Symbol,Int}
    mods::IdDict{Module,Int}
    tnames::IdDict{Core.TypeName,Int}
    types::IdDict{Any,Int}
end
Writer() = Writer(IOBuffer(), IdDict{TypeVar,Int}(), Dict{Symbol,Int}(), IdDict{Module,Int}(),
                  IdDict{Core.TypeName,Int}(), IdDict{Any,Int}())

"Serialize `x` in the format above (after `fresh_vars`): its bytes."
function ser(@nospecialize x)
    w = Writer()
    write_any(w, fresh_vars(x))
    return take!(w.io)
end

function write_uv(w::Writer, n::Integer)
    n >= 0 || throw(ArgumentError("negative length $n"))
    u = UInt64(n)
    while u >= 0x80
        write(w.io, UInt8(u & 0x7f) | 0x80)
        u >>= 7
    end
    write(w.io, UInt8(u))
    return
end
write_sv(w::Writer, n::Integer) = (v = Int64(n); write_uv(w, reinterpret(UInt64, (v << 1) ⊻ (v >> 63))))

function write_str(w::Writer, s::String)
    write_uv(w, ncodeunits(s))
    GC.@preserve s unsafe_write(w.io, pointer(s), ncodeunits(s))
    return
end
function write_sym(w::Writer, s::Symbol)
    k = get(w.syms, s, 0)
    k > 0 && return write_uv(w, k)
    write_uv(w, 0)
    write_str(w, String(s))
    w.syms[s] = length(w.syms) + 1
    return
end
function write_mod(w::Writer, m::Module)
    k = get(w.mods, m, 0)
    k > 0 && return write_uv(w, k)
    write_uv(w, 0)
    p = fullname(m)
    write_uv(w, length(p))
    foreach(s -> write_sym(w, s), p)
    w.mods[m] = length(w.mods) + 1
    return
end
function write_tname(w::Writer, tn::Core.TypeName)
    k = get(w.tnames, tn, 0)
    k > 0 && return write_uv(w, k)
    write_uv(w, 0)
    write_mod(w, tn.module)
    write_sym(w, tn.name)
    w.tnames[tn] = length(w.tnames) + 1
    return
end

function write_typed(w::Writer, @nospecialize(T), @nospecialize(x))
    if T === String
        write_str(w, x)
    elseif T === Symbol
        write_sym(w, x)
    elseif isbitstype(T)
        GC.@preserve x unsafe_write(w.io, ccall(:jl_value_ptr, Ptr{UInt8}, (Any,), x), sizeof(T))
    elseif T <: Vector
        E = T.parameters[1]
        write_uv(w, length(x))
        if isbitstype(E)
            GC.@preserve x unsafe_write(w.io, Ptr{UInt8}(pointer(x)), length(x) * sizeof(E))
        else
            pe = plain(E)
            for y in x
                pe ? write_typed(w, E, y) : write_any(w, y)
            end
        end
    else # a tuple or named tuple of a concrete type
        for i in 1:fieldcount(T)
            ft = fieldtype(T, i)
            plain(ft) ? write_typed(w, ft, getfield(x, i)) : write_any(w, getfield(x, i))
        end
    end
    return
end

function write_any(w::Writer, @nospecialize(x))
    io = w.io
    if x === nothing
        write(io, T_NOTHING)
    elseif x isa Bool
        write(io, x ? T_TRUE : T_FALSE)
    elseif x isa Symbol
        write(io, T_SYM); write_sym(w, x)
    elseif x isa String
        write(io, T_STR); write_str(w, x)
    elseif x isa Int64
        write(io, T_INT); write_sv(w, x)
    elseif x isa Int32
        write(io, T_I32); write_sv(w, x)
    elseif x isa Module
        write(io, T_MODULE); write_mod(w, x)
    elseif x isa Core.SimpleVector
        write(io, T_SVEC); write_uv(w, length(x)); foreach(y -> write_any(w, y), x)
    elseif x isa Type || x isa TypeVar || x isa Core.TypeofVararg
        write_type(w, x)
    elseif plain(typeof(x))
        write(io, T_TYPED); write_type(w, typeof(x)); write_typed(w, typeof(x), x)
    else
        write_ser(w, x)
    end
    return
end

function write_ser(w::Writer, @nospecialize(x))
    b = (io = IOBuffer(); serialize(io, x); take!(io))
    write(w.io, T_SER); write_uv(w, length(b)); write(w.io, b)
    return
end

# a type is found again by its module and name (the binding its type name is at, as for
# Serialization), else it goes through Serialization, which writes it whole
function by_name(tn::Core.TypeName)
    isdefined(tn.module, tn.name) || return false
    return getglobal(tn.module, tn.name) === tn.wrapper
end

function write_tvar_def(w::Writer, v::TypeVar)
    write_sym(w, v.name); write_any(w, v.lb); write_any(w, v.ub)
    w.tvars[v] = length(w.tvars) + 1
    return
end

function write_type(w::Writer, @nospecialize(t))
    io = w.io
    if t isa TypeVar
        k = get(w.tvars, t, 0)
        if k > 0
            write(io, T_TVARREF); write_uv(w, k)
        else
            write(io, T_TVAR); write_tvar_def(w, t)
        end
        return
    elseif t isa Core.TypeofVararg
        write(io, T_VARARG, UInt8(isdefined(t, :T) + 2isdefined(t, :N)))
        isdefined(t, :T) && write_any(w, t.T)
        isdefined(t, :N) && write_any(w, t.N)
        return
    elseif t === Union{}
        write(io, T_BOTTOM)
        return
    end
    k = get(w.types, t, 0)
    k > 0 && (write(io, T_TYPEREF); write_uv(w, k); return)
    if t isa TYPEEQ
        write(io, T_TYPEEQ); write_any(w, t.T)
    elseif t isa Union
        write(io, T_UNION); write_any(w, t.a); write_any(w, t.b)
    elseif t isa UnionAll
        u = Base.unwrap_unionall(t)
        if u isa DataType && u.name.wrapper === t && by_name(u.name)
            write(io, T_WRAPPER); write_tname(w, u.name)
        else
            write(io, T_UNIONALL); write_type(w, t.var); write_any(w, t.body)
        end
    elseif t isa DataType && by_name(t.name)
        write(io, T_DATATYPE); write_tname(w, t.name)
        if t === t.name.wrapper
            write_uv(w, 0)
        else
            write_uv(w, length(t.parameters) + 1)
            foreach(p -> write_any(w, p), t.parameters)
        end
    else
        write_ser(w, t)
    end
    w.types[t] = length(w.types) + 1 # (after it: the reader has it only then)
    return
end

# --- reading (the loader) ----------------------------------------------------------------------

mutable struct Reader
    b::Vector{UInt8}
    p::Int # the next byte
    tvars::Vector{TypeVar}
    syms::Vector{Symbol}
    mods::Vector{Module}
    tnames::Vector{Any} # the objects the names are bound to
    types::Vector{Any}
end
Reader(b::Vector{UInt8}) = Reader(b, 1, TypeVar[], Symbol[], Module[], Any[], Any[])

"The value serialized in `b` (see `ser`)."
deser(b::Vector{UInt8}) = read_any(Reader(b))

need(r::Reader, n::Int) = (r.p + n - 1 <= length(r.b) || throw(EOFError()); nothing)
function read_u8(r::Reader)
    need(r, 1)
    x = @inbounds r.b[r.p]
    r.p += 1
    return x
end
function read_uv(r::Reader)
    u = UInt64(0)
    s = 0
    while true
        b = read_u8(r)
        u |= UInt64(b & 0x7f) << s
        b < 0x80 && return Int(u)
        s += 7
        s > 63 && error("a number too long in a serialized value")
    end
end
read_sv(r::Reader) = (u = reinterpret(UInt64, read_uv(r)); reinterpret(Int64, (u >> 1) ⊻ (0 - (u & 0x1))))
function read_word(r::Reader, ::Type{T}) where {T<:Union{Int32,UInt32,Int64}}
    need(r, sizeof(T))
    x = GC.@preserve r unsafe_load(Ptr{T}(pointer(r.b, r.p)))
    r.p += sizeof(T)
    return x
end
function read_str(r::Reader)
    n = read_uv(r); need(r, n)
    s = GC.@preserve r ccall(:jl_pchar_to_string, Ref{String}, (Ptr{UInt8}, Int), pointer(r.b, r.p), n)
    r.p += n
    return s
end
function read_sym(r::Reader)
    k = read_uv(r)
    k > 0 && return r.syms[k]
    n = read_uv(r); need(r, n)
    s = GC.@preserve r ccall(:jl_symbol_n, Ref{Symbol}, (Ptr{UInt8}, Int), pointer(r.b, r.p), n)
    r.p += n
    push!(r.syms, s)
    return s
end
function read_mod(r::Reader)
    k = read_uv(r)
    k > 0 && return r.mods[k]
    n = read_uv(r)
    p = Vector{Symbol}(undef, n)
    for i in 1:n
        p[i] = read_sym(r)
    end
    m = resolve_module(Tuple(p))::Module
    push!(r.mods, m)
    return m
end
function read_tname(r::Reader)
    k = read_uv(r)
    k > 0 && return r.tnames[k]
    m = read_mod(r)
    x = getglobal(m, read_sym(r))
    push!(r.tnames, x)
    return x
end
function read_bytes(r::Reader, n::Int)
    need(r, n)
    v = r.b[r.p:r.p+n-1]
    r.p += n
    return v
end

function read_typed(r::Reader, @nospecialize(T))
    T === String && return read_str(r)
    T === Symbol && return read_sym(r)
    if isbitstype(T)
        n = sizeof(T); need(r, n)
        x = GC.@preserve r ccall(:jl_new_bits, Any, (Any, Ptr{Cvoid}), T, pointer(r.b, r.p))
        r.p += n
        return x
    elseif T <: Vector
        E = T.parameters[1]
        n = read_uv(r)
        v = ccall(:jl_alloc_array_1d, Any, (Any, Csize_t), T, n)
        ref = getfield(v, :ref)
        if isbitstype(E)
            nb = n * sizeof(E); need(r, nb)
            GC.@preserve r v unsafe_copyto!(Ptr{UInt8}(getfield(ref, :ptr_or_offset)), pointer(r.b, r.p), nb)
            r.p += nb
        else
            pe = plain(E)
            for i in 1:n
                x = pe ? read_typed(r, E) : read_any(r)
                Core.memoryrefset!(Core.memoryrefnew(ref, i, false), x, :not_atomic, false)
            end
        end
        return v
    else # a tuple or named tuple of a concrete type
        n = fieldcount(T)
        vals = Vector{Any}(undef, n)
        for i in 1:n
            ft = fieldtype(T, i)
            vals[i] = plain(ft) ? read_typed(r, ft) : read_any(r)
        end
        return ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), T, vals, n)
    end
end

function read_tvar_def(r::Reader)
    name = read_sym(r)
    lb = read_any(r)
    ub = read_any(r)
    v = TypeVar(name, lb, ub)
    push!(r.tvars, v)
    return v
end

function read_any(r::Reader)
    t = read_u8(r)
    t === T_NOTHING && return nothing
    t === T_TRUE && return true
    t === T_FALSE && return false
    t === T_SYM && return read_sym(r)
    t === T_STR && return read_str(r)
    t === T_INT && return read_sv(r)
    t === T_I32 && return Int32(read_sv(r))
    t === T_MODULE && return read_mod(r)
    if t === T_SVEC
        n = read_uv(r)
        vals = Vector{Any}(undef, n)
        for i in 1:n
            vals[i] = read_any(r)
        end
        return Core.svec(vals...)
    elseif t === T_TYPED
        return read_typed(r, read_any(r))
    elseif t === T_TVAR
        return read_tvar_def(r)
    elseif t === T_TVARREF
        return r.tvars[read_uv(r)]
    elseif t === T_VARARG
        f = read_u8(r)
        f == 0 && return Vararg
        T = read_any(r)
        f == 1 && return Vararg{T}
        return Core.apply_type(Vararg, T, read_any(r))
    elseif t === T_BOTTOM
        return Union{}
    elseif t === T_TYPEREF
        return r.types[read_uv(r)]
    end
    # a type (numbered once it is read) or a value written through Serialization
    x = if t === T_TYPEEQ
        Core.apply_type(Type, read_any(r))
    elseif t === T_UNION
        a = read_any(r)
        Core.apply_type(Union, a, read_any(r))
    elseif t === T_UNIONALL
        v = read_any(r)::TypeVar
        UnionAll(v, read_any(r))
    elseif t === T_WRAPPER
        read_tname(r)
    elseif t === T_DATATYPE
        tw = read_tname(r)
        k = read_uv(r)
        if k == 0
            tw
        elseif k == 1
            Tuple{} # (the only type of no parameters that is not its name's)
        else
            ps = Vector{Any}(undef, k - 1)
            for i in 1:k-1
                ps[i] = read_any(r)
            end
            Core.apply_type(tw, ps...)
        end
    elseif t === T_SER
        DESERIALIZE[](IOBuffer(read_bytes(r, read_uv(r))))
    else
        error("unknown tag $t in a serialized value")
    end
    # (a type written through Serialization is numbered too; another value isn't: `write_type`)
    (t !== T_SER || x isa Type) && push!(r.types, x)
    return x
end

# `deserialize`, called dynamically (for the rare value written through Serialization):
# Serialization's own code has calls on values of unknown type (`read!(io, ::Vector)` of an array
# of any element type), so packages that add methods (LibGit2, which Pkg loads, has a `cconvert`
# of a `Vector`) throw out the code of what it is inferred into. (A `Ref{Any}`: a constant
# function would be known to inference all the same.)
const DESERIALIZE = Ref{Any}(deserialize)
