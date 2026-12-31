# Wheels and plugin packages share output/ with the Linux ABI 0 subdirectory.
function(ms_prepare_package_output source_dir output_dir)
    # Older builds linked output/ to build/abi1/output. Unlink it before
    # accessing either output/ or its abi0 child, leaving the target intact.
    foreach(path IN ITEMS "${source_dir}/output" "${output_dir}")
        if(IS_SYMLINK "${path}")
            file(REMOVE "${path}")
            if(IS_SYMLINK "${path}")
                message(FATAL_ERROR "Cannot remove package output symlink: ${path}")
            endif()
        endif()
    endforeach()
    file(MAKE_DIRECTORY "${output_dir}")

    # Remove only this ABI's previous packages, including same-name wheels
    # that file(COPY) could otherwise skip when timestamps match.
    file(GLOB old_packages LIST_DIRECTORIES false
        "${output_dir}/mindspore-*.whl" "${output_dir}/mindspore-*.whl.sha256"
        "${output_dir}/mindspore-*.zip" "${output_dir}/mindspore.py*.zip")
    if(old_packages)
        file(REMOVE ${old_packages})
    endif()
endfunction()
