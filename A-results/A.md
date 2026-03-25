签到
今年的签到题分两个部分，第一个部分是题目，第二部分是关于比赛以及集群使用的一些信息。提交本题意味着同意第二部分的须知。

题目：奇怪的编译
猜一猜如下这段代码是什么编程语言？尝试编译，它的输出结果是什么？

在提交页粘贴输出结果即可。

program quine
    implicit none
    character(len=*), parameter :: code = &
        "program quine" // new_line('a') // &
        "    implicit none" // new_line('a') // &
        "    character(len=*), parameter :: code = &" // new_line('a') // &
        "        '!!STRING!!'" // new_line('a') // &
        "    character(len=1000) :: temp" // new_line('a') // &
        "    integer :: i, j" // new_line('a') // &
        "    temp = code" // new_line('a') // &
        "    j = 1" // new_line('a') // &
        "    do i = 1, len_trim(temp)" // new_line('a') // &
        "        if (temp(i:i+9) == '!!STRING!!') then" // new_line('a') // &
        "            write(*,'(a)',advance='no') code" // new_line('a') // &
        "            j = i + 10" // new_line('a') // &
        "            exit" // new_line('a') // &
        "        else" // new_line('a') // &
        "            write(*,'(a)',advance='no') temp(i:i)" // new_line('a') // &
        "        end if" // new_line('a') // &
        "    end do" // new_line('a') // &
        "    print '(a)', temp(j:len_trim(temp))" // new_line('a') // &
        "end program quine"
    character(len=1000) :: temp
    integer :: i, j
    temp = code
    j = 1
    do i = 1, len_trim(temp)
        if (temp(i:i+9) == '!!STRING!!') then
            write(*,'(a)',advance='no') code
            j = i + 10
            exit
        else
            write(*,'(a)',advance='no') temp(i:i)
        end if
    end do
    print '(a)', temp(j:len_trim(temp))
end program quine

