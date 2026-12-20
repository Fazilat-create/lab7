#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <cstdlib>

using namespace std;

int main(int argc, char** argv){
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    // Обмены MPI выполняет только главный поток процесса.
    if(provided < MPI_THREAD_FUNNELED){
        cerr << "MPI thread support is insufficient" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    int rank, nproc;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    if(argc != 5){
        if(rank == 0)
            cout << "Usage: mpirun -np p ./bin/smooth_hybrid input.dat d output.dat threads" << endl;
        MPI_Finalize();
        return 1;
    }

    int d = atoi(argv[2]);
    int threads = atoi(argv[4]);
    if(threads <= 0){
        if(rank == 0)
            cerr << "Invalid number of threads" << endl;
        MPI_Finalize();
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    const char* schedule = getenv("OMP_SCHEDULE");
    if(schedule == NULL){
        omp_set_schedule(omp_sched_static, 0);
        schedule = "static";
    }
    int m, n;
    int* full = NULL;

    // Процесс 0 читает исходное изображение.
    if(rank == 0){
        ifstream fin(argv[1]);
        if(!(fin >> m >> n) || m <= 0 || n <= 0 || d < 1 || d > 8){
            cerr << "Invalid input or d (1-8)" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        if(m % nproc != 0){
            cerr << "Number of rows must be divisible by number of processes" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        // Добавляем к строкам по одному светлому пикселю с обеих сторон.
        int w = n + 2;
        full = new int[m*w];
        for(int i = 0; i < m; i++){
            full[i*w] = 1;
            full[i*w + w-1] = 1;
            for(int j = 1; j <= n; j++){
                if(!(fin >> full[i*w + j]) ||
                   (full[i*w + j] != 0 && full[i*w + j] != 1)){
                    cerr << "Invalid pixel data" << endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                    return 1;
                }
            }
        }
        fin.close();
    }

    // Передаём размеры всем процессам.
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int w = n + 2;
    int rows = m / nproc;
    int size = (rows + 2)*w;
    int* image = new int[size];
    int* next = new int[size];

    // Массивы содержат две дополнительные граничные строки.
    for(int k = 0; k < size; k++){
        image[k] = 1;
        next[k] = 1;
    }

    // Каждый процесс получает одинаковое количество строк.
    MPI_Scatter(full, rows*w, MPI_INT, image+w, rows*w, MPI_INT,
                0, MPI_COMM_WORLD);

    // Номера соседних процессов. У крайних один сосед отсутствует.
    int up = rank - 1;
    int down = rank + 1;
    if(rank == 0) up = MPI_PROC_NULL;
    if(rank == nproc-1) down = MPI_PROC_NULL;

    int changed, total_changed;
    int iterations = 0;
    int actual_threads = 0;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    do {
        // Отправляем первую строку вверх, получаем нижнюю границу.
        MPI_Sendrecv(image+w, w, MPI_INT, up, 0,
                     image+(rows+1)*w, w, MPI_INT, down, 0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // Отправляем последнюю строку вниз, получаем верхнюю границу.
        MPI_Sendrecv(image+rows*w, w, MPI_INT, down, 1,
                     image, w, MPI_INT, up, 1,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        changed = 0;

        // Каждый процесс распределяет свои строки между потоками.
        #pragma omp parallel for reduction(+:changed) schedule(runtime)
        for(int i = 1; i <= rows; i++){
            if(i == 1)
                actual_threads = omp_get_num_threads();

            for(int j = 1; j <= n; j++){
                int k = i*w + j;

                int dark = 8 - (image[k-w-1] + image[k-w] + image[k-w+1]
                              + image[k-1] + image[k+1]
                              + image[k+w-1] + image[k+w] + image[k+w+1]);

                next[k] = image[k];
                if(dark >= d)
                    next[k] = 0;

                if(next[k] != image[k])
                    changed++;
            }
        }

        int* temp = image;
        image = next;
        next = temp;

        // Суммируем число изменений по всем процессам.
        MPI_Allreduce(&changed, &total_changed, 1, MPI_INT,
                      MPI_SUM, MPI_COMM_WORLD);
        iterations++;
    } while(total_changed > 0);

    double local_time = MPI_Wtime() - start;
    double time = 0;

    // Время всей программы определяет самый медленный процесс.
    MPI_Reduce(&local_time, &time, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    // Проверяем одинаковое число потоков во всех процессах.
    int min_threads, max_threads;
    MPI_Allreduce(&actual_threads, &min_threads, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&actual_threads, &max_threads, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    if(min_threads != threads || max_threads != threads){
        if(rank == 0)
            cerr << "Requested number of threads was not used" << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    // Собираем обработанные строки на процессе 0.
    MPI_Gather(image+w, rows*w, MPI_INT, full, rows*w, MPI_INT,
               0, MPI_COMM_WORLD);

    if(rank == 0){
        ofstream fout(argv[3]);
        fout << m << " " << n << "\n";
        for(int i = 0; i < m; i++){
            for(int j = 1; j <= n; j++){
                fout << full[i*w + j] << " ";
            }
            fout << "\n";
        }
        fout.close();

        if(!fout){
            cerr << "Cannot write output file" << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }

        cout << "method,m,n,d,processes,threads,iterations,time_seconds,schedule" << endl;
        cout << "hybrid," << m << "," << n << "," << d << "," << nproc << ","
             << actual_threads << "," << iterations << ","
             << fixed << setprecision(6) << time
             << ",\"" << schedule << "\"" << endl;

        delete[] full;
    }

    delete[] image;
    delete[] next;

    MPI_Finalize();
    return 0;
}
