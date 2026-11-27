/**
 * @file
 *
 * @brief Definition of the @ref pipe_t class and declarations
 * of its named constructor idioms.
 */
#ifndef OPENCL_WRAPPERS_PIPE_HPP_
#define OPENCL_WRAPPERS_PIPE_HPP_

#include "types.hpp"
#include "memory_object.hpp"

namespace opencl {

namespace pipe {
/**
 * Wrap the constituent fields of a @ref pipe_t object, with an actual such object.
 *
 * @ingroup nci_wrap
 *
 * @param[in] platform_handle  handle of the OpenCL platform of the pipe's context
 * @param[in] context_handle   handle of the context in which the pipe is defined,
 *                             containing the devices on which the pipe can be used.
 * @param[in] handle           handle of the pipe itself, as a memory object
 * @param[in] owning           if true, the created object will own @p handle, and will
 *                             have the OpenCL driver release the it on destruction;
 *                             if false, the created object will be a non-owning reference
 *                             for more convenient use than the raw handle, but which does
 *                             nothing on destruction; and it will assume the handle remains
 *                             valid throughout its lifetime.
 */
pipe_t wrap(
    platform::handle_t  platform_handle,
    context::handle_t   context_handle,
    handle_t            handle,
    bool                owning) noexcept;

/**
 * Obtain a fully-usable pipe object from its raw OpenCL handle and no other information.
 *
 * @ingroup nci_from_handle
 *
 * @param owning if true, the created object will own @p handle, and
 *               will have the OpenCL driver release the it on destruction;
 *               if false, the created object will only reference the program
 *               (via its handle), assume @p handle remains valid
 *               throughout its lifetime, and do nothing with it on destruction.
 *
 * @return a pipe object with its extra information fields resolved.
 */
pipe_t from_handle(handle_t handle, bool owning);

pipe_t create(
    context_t const& context,
    packet_size_t packet_size,
    capacity_t capacity_in_packets,
    memory::host_and_kernel_access_t access_spec = memory::full_access());
    // No "pipe properties - as of OpenCL 3.0 these are always null, so we ignore them"

} // namespace pipe

/**
* @brief A class representing an [OpenCL pipe](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html#_pipes)
* object, a kind of memory object used for FIFO communications by OpenCL
* kernel/device code.
*
* @note: For in-kernel functions involving pipes see the [OpenCL reference page on
* device-side pipe functions](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/pipeFunctions.html)
*/
class pipe_t : public memory::object_t {
public:
    using parent_type = memory::object_t;

protected:
    using parent_type::parent_type;

public:
    friend pipe_t pipe::wrap(
        platform::handle_t platform_handle,
        context::handle_t   context_handle,
        pipe::handle_t      handle,
        bool                owning) noexcept; // Can't I inline it?

    // TODO: Should I delete instead of move the rvalue-reference methods?

    pipe_t& operator= (pipe_t const&) = delete;
    pipe_t& operator= (pipe_t&&) = default;
    pipe_t(pipe_t const& other) = delete;
    pipe_t(pipe_t&& other) noexcept : parent_type(std::move(other)) {}

    // methods based on getinfo
    pipe::packet_size_t packet_size() const;
    size_t capacity_in_packets() const;

    // No support for now for retrieving pipe properties; they are necessarily unused as of OpenCL 3.0

}; // class pipe_t

} // namespace opencl

#endif // OPENCL_WRAPPERS_PIPE_HPP_
