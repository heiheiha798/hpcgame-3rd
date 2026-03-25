#include <iostream>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <arpa/inet.h>
#include <random>

int main() {
    int server_fd, new_socket;
    struct sockaddr_in address;
    int opt = 1;
    int addrlen = sizeof(address);

    server_fd = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR | SO_REUSEPORT, &opt, sizeof(opt));

    address.sin_family = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port = htons(19937);

    bind(server_fd, (struct sockaddr *)&address, sizeof(address));
    listen(server_fd, 3);

    std::cout << "Power Server Running on Port 19937" << std::endl;
    std::cout << "Waiting for START signal" << std::endl;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> cpu_power(100.0, 400.0);
    std::uniform_real_distribution<> other_power(0.0, 300.0);

    while (true) {
        new_socket = accept(server_fd, (struct sockaddr *)&address, (socklen_t*)&addrlen);

        char buffer[1024] = {0};
        read(new_socket, buffer, 1024);

        if (strncmp(buffer, "GET", 3) == 0) {
            double cpu = cpu_power(gen);
            double other = other_power(gen);
            char response[128];
            snprintf(response, sizeof(response), "%.2f %.2f\n", cpu, other);
            write(new_socket, response, strlen(response));
        }

        close(new_socket);
    }

    return 0;
}
