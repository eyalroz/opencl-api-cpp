/**
 * @file
 *
 * @brief Definition of the @ref program::compilation_t class, and declarations
 * of its named constructor idioms, and other related functions - including
 * the different {@ref program::compile_} functions typically used to trigger
 * a compilation of OpenCL device-side source code.
 */
#ifndef OPENCL_WRAPPERS_PROGRAM_SOURCE_HPP_
#define OPENCL_WRAPPERS_PROGRAM_SOURCE_HPP_

#include "../program.hpp"
#include "../util/optional_ref.hpp"

namespace opencl {

namespace program {

namespace source {

/**
 * Wrap the constituent fields of a @ref program::source_t object, with an actual such object.
 *
 * @ingroup nci_wrap
 *
 * @param[in] platform_handle of the OpenCL platform in which the sources will eventually be
 *                            compiled
 * @param[in] context_handle  of the context in which, and for whose devices, the sources will
 *                            eventually be compiled
 * @param[in] program_handle  of the 'program' containing the sources
 * @param[in] names           names for each of the source code text items (e.g. filenames
 *                            if they originate in files)
 * @param[in] source_texts    actual source code of each of the source items
 * @param[in] owning          if true, the created object will own @p program_handle, and
 *                            will have the OpenCL driver release the it on destruction;
 *                            if false, the created object will only reference the program
 *                            (via its handle), assume @p program_handle remains  valid
 *                            throughout its lifetime, and do nothing with it on destruction.
 *
 * @note It is possible to call this even when the source names are unknown,
 * and/or the sources are unknown - as long as the program handle had been
 * created by the appropriate OpenCL API call.
 */
source_t wrap(
    platform::handle_t               platform_handle,
    context::handle_t                context_handle,
    program::handle_t                program_handle,
    optional<dynarray<string_view>>  names,
    optional<dynarray<string_view>>  source_texts,
    bool                             owning) NOEXCEPT_IF_NDEBUG;

/**
 * Obtain a fully-usable wrapped sources object, from just
 * the raw OpenCL 'program' handle and no other information.
 *
 * @ingroup nci_from_handle
 *
 * @param owning if true, the created object will own @p handle, and
 *               will have the OpenCL driver release the it on destruction;
 *               if false, the created object will only reference the program
 *               (via its handle), assume @p handle remains valid
 *               throughout its lifetime, and do nothing with it on destruction.
 *
 * @return a sources object with its extra information fields resolved (albeit
 * to the minimum extent necessary for object construction; some information
 * is resolved lazily, if at all.)
 */
source_t from_handle(handle_t handle, bool owning = false);

} // namespace source

class source_t : public virtual program_t {
    using parent_type = program_t;
protected:
    optional<dynarray<string_view>> names_;
    optional<dynarray<string_view>> source_texts_;

protected:
    source_t(
        platform::handle_t               platform_handle,
        context::handle_t                context_handle,
        program::handle_t                program_handle,
        optional<dynarray<string_view>>  names,
        optional<dynarray<string_view>>  source_texts,
        bool owning) noexcept
    :
        parent_type(platform_handle, context_handle, program_handle, owning),
        names_(std::move(names)), source_texts_(std::move(source_texts)) {}

public:
    friend source_t source::wrap(
        platform::handle_t,
        context::handle_t,
        program::handle_t,
        optional<dynarray<string_view>>,
        optional<dynarray<string_view>>,
        bool) NOEXCEPT_IF_NDEBUG;

    // We can default the move ctor and assignment operator because the non-trivial
    // behavior only involves the base class

    source_t& operator=(source_t const&) = delete;
    // virtual source_t& operator=(source_t&&) noexcept = default;
    source_t& operator=(source_t&&) = delete;
    source_t(source_t const& other) = delete;
    source_t(source_t&& other) noexcept = default;

public:
    optional<dynarray<named_source_text_t>> named_source_texts() const;
    optional<dynarray<string_view>> const & names() const noexcept { return names_; }
    optional<dynarray<string_view>> const & source_texts() const noexcept { return source_texts_; }

    template <template <typename> class HeaderContainer>
    compilation_t compile(
        device_t const& target,
        HeaderContainer<header_t const> const& headers = {},
        optional_ref<compilation::options_t const> = {}) const;

    template <
        template <typename> class HeaderContainer,
        template <typename> class DeviceContainer
    >
    compilation_t compile(
        DeviceContainer<device_t> const& targets,
        HeaderContainer<header_t const> const& headers = {},
        optional_ref<compilation::options_t const> = {}) const;

    template <template <typename> class HeaderContainer>
    compilation_t compile(
        HeaderContainer<header_t const> const& headers = {},
        optional_ref<compilation::options_t const> = {}) const;

    link_t build(device_t const& target, optional_ref<build_options_t const> = {}) const;

    template <template <typename> class DeviceContainer>
    link_t build(DeviceContainer<device_t> const& targets, optional_ref<build_options_t const> = {}) const;

    link_t build(optional_ref<build_options_t const> = {}) const;
}; // class source_t

namespace source {

/// A placeholder for clearly indicating that a text source has no associated name,
/// in a ctor taking both a name and the source text.
static constexpr auto no_name = string_view{};

source_t create(
    context_t const&                   context,
    span<string_view> const&           source_names,
    span<input::text_source_t> const&  source_texts);

template <
    typename Container,
    typename = opencl::detail::enable_if_t<std::is_same<typename std::remove_reference<Container>::type::value_type, named_source_text_t>::value>>
source_t create(context_t const& context, Container&& named_sources);

template <template <typename> class Container>
source_t create(
    context_t const&                        context,
    Container<input::text_source_t> const&  source_texts);

// TODO: Try to avoid having this extra ctor explicitly; perhaps by generalizing the
// previous ctor to take a container of anything that's convertible into an
// input::text_source_t?
template <template <typename> class Container>
source_t create(
    context_t const&               context,
    Container<char const*> const&  source_texts);

source_t create(context_t const& context, named_source_text_t named_source);
source_t create(context_t const& context, string_view source_text);

} // namespace source

} // namespace program

} // namespace opencl

#endif // OPENCL_WRAPPERS_PROGRAM_SOURCE_HPP_
