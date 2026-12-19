#include <iostream>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <sys/time.h>
#include <omp.h>

using namespace std;

int main(int argc, char** argv){
    if(argc != 5){
        cout << "Usage: ./bin/smooth_omp input.dat d output.dat threads" << endl;
        return 1;
    }

    int d = atoi(argv[2]);
    int threads = atoi(argv[4]);
    if(threads <= 0){
        cerr << "Invalid number of threads" << endl;
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    // Способ распределения строк задаётся через OMP_SCHEDULE.
    const char* schedule = getenv("OMP_SCHEDULE");
    if(schedule == NULL){
        omp_set_schedule(omp_sched_static, 0);
        schedule = "static";
    }

    int m, n;
    ifstream fin(argv[1]);

    if(!(fin >> m >> n) || m <= 0 || n <= 0 || d < 1 || d > 8){
        cerr << "Invalid input or d (1-8)" << endl;
        return 1;
    }

    // Добавляем рамку шириной в один пиксель.
    int w = n + 2;
    int size = (m + 2) * w;
    int* image = new int[size];
    int* next = new int[size];

    // Единицы на рамке: за границей нет тёмных соседей.
    for(int k = 0; k < size; k++){
        image[k] = 1;
        next[k] = 1;
    }

    for(int i = 1; i <= m; i++){
        for(int j = 1; j <= n; j++){
            int k = i*w + j;
            if(!(fin >> image[k]) || (image[k] != 0 && image[k] != 1)){
                cerr << "Invalid pixel data" << endl;
                delete[] image;
                delete[] next;
                return 1;
            }
        }
    }
    fin.close();

    int changed;
    int iterations = 0;
    int actual_threads = 0;
    struct timeval tv1, tv2;

    gettimeofday(&tv1, NULL);

    do {
        changed = 0;

        // Каждый поток обрабатывает свои строки изображения.
        #pragma omp parallel for reduction(+:changed) schedule(runtime)
        for(int i = 1; i <= m; i++){
            // Число реально работающих потоков записывает только один поток.
            if(i == 1)
                actual_threads = omp_get_num_threads();

            for(int j = 1; j <= n; j++){
                int k = i*w + j;

                // Количество тёмных среди восьми соседей.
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

        // Результат итерации становится исходным для следующей.
        int* temp = image;
        image = next;
        next = temp;

        iterations++;
    } while(changed > 0);

    gettimeofday(&tv2, NULL);

    double time = (tv2.tv_sec - tv1.tv_sec)
                + (tv2.tv_usec - tv1.tv_usec) / 1000000.0;

    // Записываем итоговое изображение без рамки.
    ofstream fout(argv[3]);
    fout << m << " " << n << "\n";
    for(int i = 1; i <= m; i++){
        for(int j = 1; j <= n; j++){
            fout << image[i*w + j] << " ";
        }
        fout << "\n";
    }
    fout.close();

    delete[] image;
    delete[] next;

    if(!fout){
        cerr << "Cannot write output file" << endl;
        return 1;
    }

    // Результаты замера в формате CSV.
    cout << "method,m,n,d,processes,threads,iterations,time_seconds,schedule" << endl;
    cout << "omp," << m << "," << n << "," << d << ",1," << actual_threads << ","
         << iterations << "," << fixed << setprecision(6) << time
         << ",\"" << schedule << "\"" << endl;

    return 0;
}
